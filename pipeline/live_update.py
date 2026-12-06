"""Weekly live update: retrain light models on the LAPD's current crime data and track drift.

Run from the repository root:  python -m pipeline.live_update
Writes dashboard/live.json (aggregate figures only, no individual records).

Data (City of Los Angeles open-data portal, updated weekly by the LAPD):
- LAPD NIBRS Offenses (k7nn-b2ep): one row per offence, from March 2024.
- LAPD NIBRS Victims (gqf2-vm2j): one row per victim, joined by case number. The first
  listed victim of each case supplies victim age and sex. Victim descent (race) is not used.

Label: "Part 1 (rebuilt from NIBRS codes)". The 2020-2024 study uses the LAPD's own Part 1
flag, which this dataset no longer has. Here an offence counts as Part 1 when its NIBRS code
is one of the FBI's Part I offences: murder (09A), rape and other forcible sex offences
counted as rape (11A, 11B, 11C), robbery (120), aggravated assault (13A), burglary (220),
larceny-theft (23A-23H), motor vehicle theft (240) and arson (200). This is close to, but not
exactly, the LAPD's old flag.

Design:
- Each week, the latest 13 complete weeks of reports are the test window, the 8 weeks
  before it tune the models, and everything earlier trains them ("retrained" models).
- A second copy of each model is trained once on reports from 2024 only and never updated
  ("frozen" models). Scoring both week by week shows whether a model trained on old data
  still holds up (drift).
"""
import argparse
import copy
import json
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from pipeline.open_data import fetch_all

SEED = 42
PART1_CODES = {"09A", "11A", "11B", "11C", "120", "13A", "200", "220", "240",
               "23A", "23B", "23C", "23D", "23E", "23F", "23G", "23H"}
OFFENCE_COLS = ["uniquenibrno", "caseno", "date_rptd", "date_occ", "time_occ", "area_name", "nibr_code",
                "premis_desc", "weapon_desc", "hndrdth_lat", "hndrdth_lon"]
VICTIM_COLS = ["uniquevictimno", "caseno", "vict_age", "vict_sex"]
NUM_COLS = ["Year", "Month", "Weekday", "IsWeekend", "Hour", "Minute", "Vict Age", "LAT", "LON"]
CAT_COLS = ["Vict Sex", "LAT_bin", "LON_bin", "AREA NAME", "Premis Desc", "Weapon Desc"]
TREE_CAT = ["Vict Sex", "AREA NAME", "Premis Desc", "Weapon Desc"]
TEST_WEEKS, VAL_WEEKS, MIN_COUNT = 13, 8, 5
MODELS = ["Perceptron", "Logistic regression", "Neural network (scikit-learn)", "Gradient-boosted trees"]


# ---------- data ----------
def load(cache_dir):
    off = fetch_all("k7nn-b2ep", OFFENCE_COLS, "uniquenibrno", Path(cache_dir) / "offences")
    vic = fetch_all("gqf2-vm2j", VICTIM_COLS, "uniquevictimno", Path(cache_dir) / "victims")
    first = vic.assign(n=pd.to_numeric(vic["uniquevictimno"].str.rsplit("_", n=1).str[-1], errors="coerce"))
    first = first.sort_values(["caseno", "n"]).drop_duplicates("caseno")[["caseno", "vict_age", "vict_sex"]]
    return off.merge(first, on="caseno", how="left")


def features(raw):
    df = pd.DataFrame(index=raw.index)
    occ = pd.to_datetime(raw["date_occ"], errors="coerce")
    df["Reported"] = pd.to_datetime(raw["date_rptd"], errors="coerce").dt.normalize()
    t = pd.to_numeric(raw["time_occ"], errors="coerce").fillna(0).astype(int).clip(0, 2359)
    df["Year"] = occ.dt.year.astype(float)
    df["Month"] = occ.dt.month.astype(float)
    df["Weekday"] = occ.dt.day_of_week.astype(float)
    df["IsWeekend"] = (df["Weekday"] >= 5).astype(float)
    df["Hour"] = (t // 100).clip(0, 23).astype(float)
    df["Minute"] = (t % 100).clip(0, 59).astype(float)
    age = pd.to_numeric(raw["vict_age"], errors="coerce")
    df["Vict Age"] = age.mask((age <= 0) | (age > 110)).astype(float)
    lat, lon = pd.to_numeric(raw["hndrdth_lat"], errors="coerce"), pd.to_numeric(raw["hndrdth_lon"], errors="coerce")
    in_la = lat.between(33.70, 34.35) & lon.between(-118.67, -118.15)
    df["LAT"], df["LON"] = lat.where(in_la), lon.where(in_la)
    df["LAT_bin"] = df["LAT"].round(2).map(lambda v: "Unknown" if pd.isna(v) else f"{v:.2f}")
    df["LON_bin"] = df["LON"].round(2).map(lambda v: "Unknown" if pd.isna(v) else f"{v:.2f}")
    for out, col in [("Vict Sex", "vict_sex"), ("AREA NAME", "area_name"), ("Premis Desc", "premis_desc"),
                     ("Weapon Desc", "weapon_desc")]:
        df[out] = raw[col].fillna("").astype(str).str.strip().str.upper().replace({"": "Unknown"})
    df["Vict Sex"] = df["Vict Sex"].str[:1].replace({"U": "Unknown"})
    df["y"] = raw["nibr_code"].astype(str).str.strip().str.upper().isin(PART1_CODES).astype(int)
    # Keep offences that occurred from 2023 and were reported from March 2024 (the dataset's baseline)
    keep = occ.ge("2023-01-01") & df["Reported"].ge("2024-03-01")
    return df[keep].reset_index(drop=True)


# ---------- models ----------
def preprocessor(cat_cols):
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUM_COLS),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50))]), cat_cols),
    ])


def best_threshold(y, s):
    grid = np.quantile(s, np.linspace(0.02, 0.98, 97))
    return float(grid[int(np.argmax([f1_score(y, s >= g, average="macro") for g in grid]))])


def fit_models(tr, va, drop_weapon=False):
    """Train the four light models; return {name: (score_fn, threshold, seconds)}."""
    cats = [c for c in CAT_COLS if not (drop_weapon and c == "Weapon Desc")]
    tcat = [c for c in TREE_CAT if not (drop_weapon and c == "Weapon Desc")]
    ytr, yva = tr["y"].to_numpy(), va["y"].to_numpy()
    prep = preprocessor(cats).fit(tr[NUM_COLS + cats])
    sparse = lambda d: prep.transform(d[NUM_COLS + cats]).tocsr().astype(np.float32)
    Xtr, Xva = sparse(tr), sparse(va)
    w = len(ytr) / (2 * np.bincount(ytr, minlength=2).clip(1))
    out = {}

    t0 = time.time()
    best = None
    for alpha in [1e-5, 1e-4]:
        for eta0 in [1.0, 0.1]:
            m = Perceptron(penalty="l2", alpha=alpha, eta0=eta0, max_iter=1000, tol=1e-3,
                           class_weight="balanced", random_state=SEED).fit(Xtr, ytr)
            auc = roc_auc_score(yva, m.decision_function(Xva))
            if best is None or auc > best[0]:
                best = (auc, m)
    cal = CalibratedClassifierCV(FrozenEstimator(best[1]), method="sigmoid").fit(Xva, yva)
    out["Perceptron"] = (lambda d, c=cal: c.predict_proba(sparse(d))[:, 1], cal, time.time() - t0)

    t0 = time.time()
    best = None
    for c in [0.1, 1.0]:
        m = LogisticRegression(C=c, max_iter=1000, class_weight="balanced").fit(Xtr, ytr)
        auc = roc_auc_score(yva, m.predict_proba(Xva)[:, 1])
        if best is None or auc > best[0]:
            best = (auc, m)
    out["Logistic regression"] = (lambda d, m=best[1]: m.predict_proba(sparse(d))[:, 1], best[1], time.time() - t0)

    t0 = time.time()
    clf = MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-4, batch_size=2048, learning_rate_init=1e-3,
                        random_state=SEED)
    rng, best, wait = np.random.default_rng(SEED), None, 0
    for _ in range(30):
        order = rng.permutation(Xtr.shape[0])
        clf.partial_fit(Xtr[order], ytr[order], sample_weight=w[ytr[order]], classes=[0, 1])
        auc = roc_auc_score(yva, clf.predict_proba(Xva)[:, 1])
        if best is None or auc > best[0]:
            best, wait = (auc, copy.deepcopy(clf)), 0
        else:
            wait += 1
            if wait >= 3:
                break
    out["Neural network (scikit-learn)"] = (lambda d, m=best[1]: m.predict_proba(sparse(d))[:, 1], best[1], time.time() - t0)

    t0 = time.time()
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan, encoded_missing_value=np.nan,
                         min_frequency=50, max_categories=250, dtype=np.float32).fit(tr[tcat])
    dense = lambda d: np.hstack([d[NUM_COLS].to_numpy(np.float32), enc.transform(d[tcat])])
    cat_idx = list(range(len(NUM_COLS), len(NUM_COLS) + len(tcat)))
    gbt = HistGradientBoostingClassifier(learning_rate=0.1, max_leaf_nodes=127, max_iter=1000, categorical_features=cat_idx,
                                         class_weight="balanced", early_stopping=True, scoring="roc_auc",
                                         n_iter_no_change=20, random_state=SEED).fit(dense(tr), ytr, X_val=dense(va), y_val=yva)
    out["Gradient-boosted trees"] = (lambda d, m=gbt: m.predict_proba(dense(d))[:, 1], gbt, time.time() - t0)

    return {k: (fn, best_threshold(yva, fn(va)), secs) for k, (fn, _, secs) in out.items()}


def auc_or_none(y, s):
    return round(float(roc_auc_score(y, s)), 4) if len(np.unique(y)) == 2 and len(y) >= MIN_COUNT else None


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", help="folder to keep downloaded pages between runs (default: a fresh temporary folder)")
    ap.add_argument("--out", default="dashboard/live.json")
    args = ap.parse_args()

    cache = args.cache or tempfile.mkdtemp(prefix="lacrime-")
    raw = load(cache)
    df = features(raw)

    # complete weeks only (Monday to Sunday), by report date
    week = df["Reported"] - pd.to_timedelta(df["Reported"].dt.day_of_week, unit="D")
    last_complete = week.max() - pd.Timedelta(days=7) if df["Reported"].max().day_of_week < 6 else week.max()
    # the portal receives recent reports late: drop latest weeks still filling up
    # (fewer than 85% of the median of the 8 weeks before them)
    per_week = week.value_counts().sort_index()
    while True:
        prior = per_week[per_week.index < last_complete].tail(8)
        if len(prior) < 8 or per_week.get(last_complete, 0) >= 0.85 * prior.median():
            break
        last_complete -= pd.Timedelta(days=7)
    df, week = df[week <= last_complete].reset_index(drop=True), week[week <= last_complete].reset_index(drop=True)
    test_start = last_complete - pd.Timedelta(weeks=TEST_WEEKS - 1)
    val_start = test_start - pd.Timedelta(weeks=VAL_WEEKS)
    tr, va, te = df[week < val_start], df[(week >= val_start) & (week < test_start)], df[week >= test_start]
    te_week = week[week >= test_start]

    retrained = fit_models(tr, va)
    no_weapon = fit_models(tr, va, drop_weapon=True)
    # frozen: trained once on 2024 reports (validation: the last 8 weeks of 2024)
    f_end = pd.Timestamp("2025-01-01")
    f_tr = df[(df["Reported"] < f_end - pd.Timedelta(weeks=VAL_WEEKS))]
    f_va = df[(df["Reported"] >= f_end - pd.Timedelta(weeks=VAL_WEEKS)) & (df["Reported"] < f_end)]
    frozen = fit_models(f_tr, f_va)

    yte = te["y"].to_numpy()
    models = []
    for name in MODELS:
        fn, thr, secs = retrained[name]
        s = fn(te)
        pred = (s >= thr).astype(int)
        models.append({"name": name, "ROC-AUC": auc_or_none(yte, s), "Accuracy": round(float(accuracy_score(yte, pred)), 4),
                       "Macro F1": round(float(f1_score(yte, pred, average="macro")), 4), "train seconds": round(secs, 1),
                       "without weapon": auc_or_none(yte, no_weapon[name][0](te))})

    # weekly ROC-AUC from 2025 on: frozen models on every week, retrained models on the test window
    all_weeks = sorted(w for w in week.unique() if w >= f_end)
    frozen_scores = {name: frozen[name][0](df[week >= f_end]) for name in MODELS}
    wk_after = week[week >= f_end].to_numpy()
    y_after = df.loc[week >= f_end, "y"].to_numpy()
    drift = {"weeks": [w.strftime("%Y-%m-%d") for w in all_weeks], "records": [], "part1_share": [],
             "frozen": {n: [] for n in MODELS}, "retrained": {n: [] for n in MODELS}}
    te_scores = {name: retrained[name][0](te) for name in MODELS}
    for w in all_weeks:
        k = wk_after == np.datetime64(w)
        drift["records"].append(int(k.sum()))
        drift["part1_share"].append(round(float(y_after[k].mean()), 4) if k.sum() >= MIN_COUNT else None)
        kt = (te_week == w).to_numpy()
        for name in MODELS:
            drift["frozen"][name].append(auc_or_none(y_after[k], frozen_scores[name][k]))
            drift["retrained"][name].append(auc_or_none(yte[kt], te_scores[name][kt]) if kt.any() else None)

    # error rates by recorded victim sex in the test window (false positive and false negative rates)
    labels = {"F": "Female", "M": "Male", "X": "X (unknown or not a person)"}
    sex = te["Vict Sex"].map(labels).fillna("Not recorded").to_numpy()
    fairness = []
    for g in ["Female", "Male", "X (unknown or not a person)", "Not recorded"]:
        k = sex == g
        neg, pos = (yte[k] == 0).sum(), (yte[k] == 1).sum()
        row = {"group": g, "records": int(k.sum()), "part1_share": round(float(yte[k].mean()), 4) if k.sum() >= MIN_COUNT else None}
        for name in MODELS:
            pred = te_scores[name][k] >= retrained[name][1]
            row[name] = {"FPR": round(float((pred & (yte[k] == 0)).sum() / neg), 4) if neg >= MIN_COUNT else None,
                         "FNR": round(float((~pred & (yte[k] == 1)).sum() / pos), 4) if pos >= MIN_COUNT else None}
        if k.sum() >= MIN_COUNT:
            fairness.append(row)

    out = {
        "updated": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "data_through": (last_complete + pd.Timedelta(days=6)).strftime("%Y-%m-%d"),
        "source": "LAPD NIBRS Offenses (k7nn-b2ep) and Victims (gqf2-vm2j), data.lacity.org",
        "label": "Part 1 (rebuilt from NIBRS codes)",
        "windows": {"train_to": (val_start - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                    "validation": [val_start.strftime("%Y-%m-%d"), (test_start - pd.Timedelta(days=1)).strftime("%Y-%m-%d")],
                    "test": [test_start.strftime("%Y-%m-%d"), (last_complete + pd.Timedelta(days=6)).strftime("%Y-%m-%d")]},
        "counts": {"offences": int(len(df)), "train": int(len(tr)), "validation": int(len(va)), "test": int(len(te)),
                   "test_part1_share": round(float(yte.mean()), 4)},
        "models": models, "drift": drift, "fairness": fairness, "min_count": MIN_COUNT,
    }
    Path(args.out).write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {args.out}: {len(df):,} offences, test {test_start:%d %b %Y} to {last_complete + pd.Timedelta(days=6):%d %b %Y}")
    for m in models:
        print(f"  {m['name']:32s} ROC-AUC {m['ROC-AUC']}  without weapon {m['without weapon']}  {m['train seconds']} s")


if __name__ == "__main__":
    main()

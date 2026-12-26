"""Check the dashboard's main claims from the counts inside the page. No download, no training.

Run from the repository root:  python -m pipeline.check_counts          prints the figures
                               python -m pipeline.check_counts --write  also stores them in the page

The page (dashboard/index.html) holds packed tables of counts written by the notebook. From them this script works out:
- a plain table of averages: the Part 1 share for each place, 3-hour band, victim age band and sex in 2020 to 2022,
  used to rank the 2024 records. Its threshold is chosen on 2023, as for the models. No weapon field, no learning.
- how the two exported models rank 2024 records when a female or male victim is recorded.
- how many records each year have no victim sex.
Small combinations (under 5 records) are withheld in the page, so results can differ from full data in the third decimal.
"""
import argparse
import base64
import json
import re
from collections import defaultdict
from pathlib import Path

PAGE = Path("dashboard/index.html")
AREA, YEAR, HOUR, SEX, AGE, PLACE = range(6)
# Error rates by victim sex on the 2024 test year, copied from the notebook's section 14 (full data).
FAIRNESS = [("Female", 36106, .538, .220, .270, .156, .317), ("Male", 43168, .647, .341, .205, .294, .188),
            ("X (unknown or not a person)", 19076, .607, .868, .066, .259, .111),
            ("Not recorded", 29217, .985, .995, .000, .167, .007)]


def block(html, name):
    return re.search(rf'<script id="{name}" type="application/json">(.*?)</script>', html, re.S)


def integers(text):
    out, value, shift = [], 0, 0
    for byte in base64.b64decode(text):
        value |= (byte & 127) << shift
        if byte & 128:
            shift += 7
        else:
            out.append(value)
            value = shift = 0
    return out


def cells(cube, radix):
    """Yield (field codes, records, Part 1 records) for every combination in a packed table."""
    counts = integers(cube["n"])
    part1 = integers(cube["p1"]) if "p1" in cube else [0] * len(counts)
    key = 0
    for step, n, p in zip(integers(cube["key"]), counts, part1):
        key += step
        rest, fields = key, []
        for base in reversed(radix):
            fields.append(rest % base)
            rest //= base
        yield tuple(reversed(fields)), n, p


def auc(pos, neg):
    """Chance that a random Part 1 record scores above a random Part 2 record; {score: records} for each group."""
    wins = below = 0
    for s in sorted(set(pos) | set(neg)):
        wins += pos.get(s, 0) * (below + neg.get(s, 0) / 2)
        below += neg.get(s, 0)
    return wins / sum(pos.values()) / sum(neg.values())


def averages_table(main, fields=(HOUR, SEX, AGE, PLACE)):
    seen = defaultdict(lambda: [0, 0])
    for f, n, p in main:
        if f[YEAR] <= 2:                                   # 2020 to 2022
            cell = seen[tuple(f[i] for i in fields)]
            cell[0] += n
            cell[1] += p
    overall = sum(c[1] for c in seen.values()) / sum(c[0] for c in seen.values())
    score = lambda f: (lambda c: c[1] / c[0] if c else overall)(seen.get(tuple(f[i] for i in fields)))

    def judge(year, threshold):
        tp = fp = fn = tn = 0
        for f, n, p in main:
            if f[YEAR] == year:
                if score(f) >= threshold:
                    tp, fp = tp + p, fp + n - p
                else:
                    fn, tn = fn + p, tn + n - p
        f1 = (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fp + fn)) / 2
        return (tp + tn) / (tp + fp + fn + tn), f1

    threshold = max((i / 50 for i in range(10, 45)), key=lambda t: judge(3, t)[1])   # tuned on 2023
    pos, neg = defaultdict(int), defaultdict(int)
    for f, n, p in main:
        if f[YEAR] == 4:
            pos[score(f)] += p
            neg[score(f)] += n - p
    accuracy, f1 = judge(4, threshold)
    return {"auc": round(auc(pos, neg), 3), "accuracy": round(accuracy, 3), "f1": round(f1, 3)}


def known_victim(data, cube):
    """ROC-AUC on 2024 records: all of them, and only those with a female or male victim (scores in 0.05 steps)."""
    groups = {"all": ({}, {}), "known": ({}, {})}
    for (_, sex, _, y, b), n, _ in cells(data[cube], data["radix_test"]):
        if y < 2 and b < 20:
            for g in ("all", "known") if sex < 2 else ("all",):
                groups[g][y][b] = groups[g][y].get(b, 0) + n
    return {g: round(auc(d[1], d[0]), 3) for g, d in groups.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true", help="store the figures in the page")
    args = ap.parse_args()
    html = PAGE.read_text(encoding="utf-8")
    data = json.loads(block(html, "dashboard-data").group(1))
    counts = list(cells(data["cube_main"], data["radix_main"]))
    table = averages_table(counts)
    print(f"{sum(n for _, n, _ in counts):,} records in the page")
    print("Plain table of averages on 2024:", table)
    for name, cube in [("Neural network", "cube_nn"), ("Perceptron", "cube_perc")]:
        print(f"{name} ROC-AUC on 2024:", known_victim(data, cube))
    for y in range(5):
        total = sum(n for f, n, _ in counts if f[YEAR] == y)
        blank = sum(n for f, n, _ in counts if f[YEAR] == y and f[SEX] == 3)
        print(f"{2020 + y}: {total:,} records, {blank / total:.1%} with no victim sex")
    if args.write:
        checks = {"table": table, "fairness": [
            {"group": g, "records": n, "part1_share": s, "perceptron": {"FPR": a, "FNR": b}, "nn": {"FPR": c, "FNR": d}}
            for g, n, s, a, b, c, d in FAIRNESS]}
        m = block(html, "checks-data")
        PAGE.write_text(html[:m.start(1)] + json.dumps(checks, separators=(",", ":")) + html[m.end(1):], encoding="utf-8", newline="\n")
        print("wrote", PAGE)


if __name__ == "__main__":
    main()

"""Download a dataset from the City of Los Angeles open-data portal (data.lacity.org).

The portal limits how much one request returns and sometimes drops long transfers,
so rows are fetched in pages ordered by a unique key column ("keyset" paging: each
page asks for keys after the last one received). Pages are saved as they arrive, so
an interrupted download resumes where it stopped, and the total is checked against
the portal's own count at the end.

An optional free app token raises the portal's rate limits. It is read from the
environment variable LA_OPEN_DATA_APP_TOKEN and never stored in this repository.
"""
import io
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

BASE = "https://data.lacity.org/resource/"


def _get(url, timeout=300):
    req = urllib.request.Request(url, headers={"User-Agent": "la-crime-study/1.0"})
    token = os.environ.get("LA_OPEN_DATA_APP_TOKEN")
    if token:
        req.add_header("X-App-Token", token)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _query(dataset, fmt, params):
    return BASE + dataset + "." + fmt + "?" + urllib.parse.urlencode(params)


def count(dataset, where=None):
    params = {"$select": "count(*) as n"}
    if where:
        params["$where"] = where
    return int(json.loads(_get(_query(dataset, "json", params), 120))[0]["n"])


def fetch_all(dataset, columns, key, cache_dir, where=None, page_size=25_000, tries=7, verbose=True):
    """Return every row of `dataset` (optionally filtered by `where`) as text columns.

    `key` must be a unique column; pages are cached in `cache_dir`.
    """
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    expected = count(dataset, where)
    files = sorted(cache.glob("page_*.csv"))
    frames = [pd.read_csv(f, dtype=str, keep_default_na=False, na_values=[""]) for f in files]
    have = sum(len(f) for f in frames)
    last = frames[-1][key].max() if frames else None
    if verbose:
        print(f"{dataset}: {expected:,} rows expected, {have:,} already cached")

    while have < expected:
        # keys go inside quotes in the query; a quote mark in a key is doubled, as the query language requires
        cond = [f"{key} > '{str(last).replace(chr(39), chr(39) * 2)}'"] if last is not None else []
        if where:
            cond.append(f"({where})")
        params = {"$select": ",".join(columns), "$order": key, "$limit": page_size}
        if cond:
            params["$where"] = " AND ".join(cond)
        for attempt in range(1, tries + 1):
            try:
                page = pd.read_csv(io.BytesIO(_get(_query(dataset, "csv", params))), dtype=str,
                                   keep_default_na=False, na_values=[""])
                break
            except Exception as e:  # network drops: wait and try again
                if verbose:
                    print(f"  retry {attempt}/{tries} after {type(e).__name__}")
                time.sleep(10 * attempt)
        else:
            raise RuntimeError(f"{dataset}: could not download the page after key {last}")
        if page.empty:
            break
        f = cache / f"page_{len(frames):05d}.csv"
        page.to_csv(f, index=False)
        frames.append(page)
        have += len(page)
        last = page[key].max()
        if verbose:
            print(f"  {have:,} / {expected:,}")

    rows = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)
    rows = rows.drop_duplicates(key).sort_values(key, kind="stable", ignore_index=True)
    if len(rows) != expected:
        raise RuntimeError(f"{dataset}: download incomplete, {len(rows):,} of {expected:,} rows")
    return rows

# Handover

What this project is, how it fits together and what to watch for. Last updated 27 December 2026.

## In one paragraph

Five models sort one million LAPD records into Part 1 ("serious") or Part 2. A notebook trains them and writes counts into a single web page. A weekly job tests light versions on newer LAPD data. The page is the front door; the README holds the findings.

## Where things are

| Part | What it does |
|---|---|
| `la_crime_perceptron_nn.ipynb` | Downloads, trains, tests, and writes the `dashboard-data` block in the page and the charts in `images/` |
| `pipeline/check_counts.py` | Recomputes the table of averages, the known-victim scores and the no-victim shares from the page's own counts. `--write` stores them in the `checks-data` block |
| `dashboard/index.html` | The page: one file, plain CSS and JavaScript. Only the map uses a library, Leaflet from cdnjs, with OpenStreetMap tiles. If either fails to load, the rest still works |
| `dashboard/live.json` | Weekly figures, written by the job. Don't edit by hand |
| `dashboard/api/latest.js` | Small Vercel function behind the "last 35 days" bars. Works only on Vercel |
| `pipeline/live_update.py`, `pipeline/open_data.py` | The weekly job and its downloader |
| `.github/workflows/live-update.yml` | Runs the job on Tuesdays, 06:00 UTC |
| `archive/v1/` | The original course notebook |

## Publishing

Vercel publishes the `dashboard/` folder from `main`, so anything merged to `main` goes live. The weekly job also commits to `main`: pull before you push.

## After re-running the notebook

1. Run `python -m pipeline.check_counts --write`.
2. If the fairness table in section 14 changed, copy the new rates into `FAIRNESS` in `check_counts.py` and run step 1 again.
3. Compare the numbers written in words in `dashboard/index.html` and `README.md`. They are not updated for you.

## Design

Off-white page, orange opening band, Fraunces for headings, Inter for text. Orange always means serious (Part 1), blue means the rest. Light and dark versions follow the reader's setting. The notebook's own charts still use the older colours.

## Rules to keep

- Counts only, never a single record, and no count under 5.
- No forecasts of who or where. No ranking of areas by crime: the map shows what was recorded and says so, with no list of best or worst areas.
- "Serious" always comes with the note that it is the FBI's list.

## Known limits

- The latest wording changes to the notebook (sections 5 and 16) were made without re-running it. Its results are from the 6 December 2026 run; a full re-run on 24 December matched the main scores to within 0.01.
- The known-victim scores use probabilities rounded to 0.05, so they can be off by about 0.002.
- Weekly scores and 2024 scores use different files and labels. Don't compare them.

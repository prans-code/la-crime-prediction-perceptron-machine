# LA crime records

**Can a simple model tell serious crime records from the rest?** Mostly, yes. From when, where and how a crime was recorded, the best of five models sorts 84 in every 100 Los Angeles police records correctly. Answering "serious" every time gets 69.

**[Open the interactive page](https://la-crime-prediction-perceptron-mach.vercel.app/)**: pick a place and a time, see what records like that turned out to be, then look at what the models add and explore a map of the 21 police areas.

![The opening of the page](images/page.png)

"Serious" here means the FBI's **Part 1** list: homicide, rape, robbery, aggravated assault, burglary, theft, vehicle theft and arson. Everything else is Part 2. It is a reporting category and not a measure of harm: shoplifting is on the list and simple assault is not.

## What I found

1,004,894 records from 2020 to 2024, all of them used. Models learn from 2020 to 2022, are tuned on 2023 and are scored on 2024.

| Model | Correct | ROC-AUC | Macro F1 | Training |
|---|---:|---:|---:|---:|
| Always "serious" | 68.8% | 0.500 | 0.408 | none |
| Table of averages (no weapon field, no learning) | 74.7% | 0.801 | 0.700 | none |
| Perceptron | 78.4% | 0.820 | 0.741 | 2 s |
| Logistic regression | 79.9% | 0.869 | 0.769 | 6 s |
| Neural network (scikit-learn) | 82.5% | 0.893 | 0.800 | 50 s |
| Neural network (TensorFlow) | 82.7% | 0.896 | 0.804 | 61 s |
| **Gradient-boosted trees** | **84.0%** | **0.907** | **0.814** | 47 s |

ROC-AUC is how often a model ranks a random Part 1 record above a random Part 2 record; 0.5 is a coin toss. Macro F1 gives both groups equal weight. Times are from one laptop.

1. **One field gives a lot away.** The officer who classifies the crime also fills in the weapon field. Without it the Perceptron falls from 0.820 to 0.700, below a plain table of past averages (0.801). The other models lose about 0.04.
2. **2024 was an easier test, not a harder one.** The LAPD changed records systems on 7 March 2024 and this file stopped receiving most new records. In what remains, 23% have no victim sex, up from 13% in 2023, and 98.5% of those are Part 1. On January to March 2024 alone the trees score 0.894 instead of 0.907. On records with a female or male victim, the TensorFlow network scores 0.843 instead of 0.896. An earlier version of this README said the year was harder; that was wrong.
3. **The file makes crime look 45% lower in 2024. That is the change of system.** The LAPD's own estimates are about 7% lower for property crime and 8% lower for violent crime ([LAPD, 2024 figures](https://mayor.lacity.gov/news/lapd-releases-2024-end-year-crime-statistics-city-los-angeles)).
4. **Mistakes are uneven.** The network misses 31.7% of serious records with a female victim and 18.8% with a male victim. False alarms run the other way: 15.6% and 29.4%. In the training years 43% of records with a female victim were Part 1, against 59% with a male victim.
5. **A model trained once did not go stale.** On the LAPD's newer data, trees trained only on 2024 reports averaged 0.77 in early 2025 and 0.79 in autumn 2026. Trees retrained each week score 0.84, which may simply reflect more training records.

## What this can't tell you

- **The police already know the answer.** Part 1 or Part 2 follows from the offence code on each record. That code is kept from the models, so this studies how much the other details give away. It is not a tool.
- **Records show policing as well as crime.** A crime appears only if someone reports or finds it. Predictive-policing software run on Oakland drug arrests pointed mainly at Black neighbourhoods, although estimates suggested drug use was spread across the city ([Lum and Isaac, 2016](https://academic.oup.com/jrssig/article/13/5/14/7029190)). Predictions can also feed back into the records they learn from ([Ensign et al., 2018](https://proceedings.mlr.press/v81/ensign18a.html)).
- **It does not forecast crime** and must not be used for decisions about people, places or police deployment.
- **Counts only.** The page never shows a single record, and no count covers fewer than 5.

## How it works

- **Clues (15):** year, month, weekday, weekend, hour, minute, victim age and sex, latitude, longitude, both rounded to about 1 km, LAPD area, type of premises, weapon.
- **Cleaning:** victim ages of 0 or below or above 110, and coordinates outside Los Angeles, count as missing. Blank text becomes `Unknown`.
- **Preprocessing:** fitted on 2020 to 2022 only and shared by the Perceptron, logistic regression and both networks (385 columns). The trees read the original fields.
- **Tuning:** settings, early stopping and each model's threshold are chosen on 2023. The Perceptron's scores are turned into probabilities with sigmoid calibration.
- **Weekly job:** every Tuesday a GitHub Action downloads the LAPD's newer NIBRS files, rebuilds Part 1 from the offence codes, retrains the four light models and writes `dashboard/live.json`. Its scores are not comparable with the table above, because the newer files count offences differently.

## Run it

Check the page's claims in a few seconds, with no download and nothing to install beyond Python 3.12:

```bash
python -m pipeline.check_counts
```

Run the full study (about 4 GB of free memory; the first run downloads a million records, which took from 3 to 70 minutes, and then trains for about 15):

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace la_crime_perceptron_nn.ipynb
python -m pipeline.check_counts --write
```

See the page locally: `python -m http.server`, then open http://localhost:8000/dashboard/.

[HANDOVER.md](HANDOVER.md) explains how the parts fit together and what is left to do. The original course notebook is in [`archive/`](archive/).

## Data and licences

City of Los Angeles open data, released under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/): [Crime Data from 2020 to 2024](https://data.lacity.org/Public-Safety/Crime-Data-from-2020-to-Present/2nrs-mtv8), [NIBRS Offenses](https://data.lacity.org/d/k7nn-b2ep) and [NIBRS Victims](https://data.lacity.org/d/gqf2-vm2j). Map: © OpenStreetMap contributors, drawn with Leaflet. Fonts: Fraunces and Inter, SIL Open Font License (texts in `dashboard/fonts/`). Code: [MIT](LICENSE).

By Prangon Sarwar.

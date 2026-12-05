# LA crime records: Perceptron and neural network

Classifying one million Los Angeles Police Department crime records as Part 1 or Part 2 with a calibrated Perceptron and a small neural network, and asking what recorded police data can and cannot tell us.

**Interactive dashboard:** https://prans-code.github.io/la-crime-prediction-perceptron-machine/dashboard/ (or open `dashboard/index.html` from a download of this repository)

The dashboard is one static page with its data embedded. It has cross-filters (area, year, hour range, victim sex, victim age band, premises), a map of the 21 LAPD areas, a weekday-by-hour heatmap, a threshold explorer that recomputes confusion matrices, precision and recall for both models, error rates by group and the weapon-field side test. It works on GitHub Pages and when opened directly from disk.

The page holds counts only, never individual records. No published count covers fewer than 5 records: in smaller combinations the most sensitive detail (victim age band first, then victim sex, then other fields) is withheld and merged into a "withheld" category, so totals still add up. To keep that rule without losing much detail, the hour filter works in 3-hour steps, the weekday-by-hour heatmap responds to area and year, and the model views respond to area, victim sex and age band.

## The task

US crime reporting splits offences into **Part 1** (homicide, rape, robbery, aggravated assault, burglary, theft, vehicle theft, arson) and **Part 2** (all other offences). Given when and where a crime happened, the type of premises, the weapon recorded and basic victim details, the models predict which group the record belongs to.

The project starts with the simplest linear classifier, a Perceptron, and then builds a multi-layer perceptron (a neural network with hidden layers) on exactly the same inputs and preprocessing. A logistic regression is included as a stronger linear reference, and a majority-class baseline sets the floor.

## Why this needs care: crime data and prediction

This project classifies records that already exist. It does not forecast where or when crime will happen, and it is not a predictive-policing tool. It still learns from police records, so the same cautions apply.

- **Records measure policing as well as crime.** A record exists only when a crime is reported to, or found by, the police and then written down. Running a predictive-policing algorithm on Oakland drug-arrest records sent attention mainly to Black neighbourhoods, while public-health estimates suggested drug use was spread across the city ([Lum and Isaac, 2016](https://academic.oup.com/jrssig/article/13/5/14/7029190)). A model trained on records inherits where police looked.
- **Predictions can feed back into the data.** If a model's output sends officers somewhere, they record more crime there, the next round of data "confirms" the model, and the loop repeats. Ensign and colleagues showed mathematically how this can run away, and that reports from the public soften it but do not remove it ([Ensign et al., 2018](https://proceedings.mlr.press/v81/ensign18a.html)).
- **Los Angeles has lived this debate.** The LAPD used the PredPol place-prediction software from 2011 and stopped in April 2020, after a 2019 Inspector General review found the department's data could not show whether its data-driven programmes worked ([LA Office of the Inspector General, 2019](https://www.oig.lacity.org/_files/ugd/b2dd23_21f6fe20f1b84c179abf440d4c049219.pdf)). The department cited cost; community campaigners credited their own pressure.
- **What this project does about it:** it tests models on a later year rather than a random sample, checks error rates by victim sex and by area, tests how much one officer-recorded field (weapon) gives the answer away, publishes only aggregate counts of 5 or more, and states plainly below what the models must not be used for.

## Results

All 1,004,894 records, split by date: train on 2020 to 2022, tune on 2023, test once on 2024.

| Model | ROC-AUC | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Majority baseline (always Part 1) | 0.500 | 0.688 | 0.408 |
| Calibrated Perceptron | 0.820 | 0.784 | 0.741 |
| Logistic regression | 0.869 | 0.799 | 0.769 |
| **Neural network (MLP)** | **0.896** | **0.828** | **0.802** |

- **ROC-AUC** is the chance that a random Part 1 record gets a higher score than a random Part 2 record (0.5 is guessing). It does not depend on a threshold.
- **Accuracy** and **macro F1** (the average F1 score of the two classes) use a threshold chosen on 2023 for each model.
- The neural network finds Part 1 records as often as the Perceptron (recall 0.864 against 0.866) while wrongly labelling far fewer Part 2 records (Part 2 recall 0.748 against 0.604).
- On January to March 2024 alone, before most of the shift in record mix described below, ROC-AUC is 0.819 (Perceptron), 0.856 (logistic regression) and 0.884 (neural network).

![ROC curves on the 2024 test year](images/roc_curves.png)

## Data

![Records and Part 1 share per quarter](images/part1_share_by_quarter.png)

Record counts are steady until early 2024, then fall while the Part 1 share rises from about 60% to 80%. This coincides with the LAPD's move to a new records system, after which this dataset stopped receiving most new records. The 2024 test year therefore differs from the training years, which makes the time-based test harder than a random split and shows how the models hold up when the data change.

![Records and Part 1 share by weekday and hour](images/hour_weekday_heatmap.png)

Most records fall in the afternoon and evening. The noon spike is partly a recording habit (12:00 is often entered when the time is unknown). The Part 1 share is highest overnight, when many vehicle thefts and burglaries are recorded.

## Method

**Inputs (15):** year, month, weekday, weekend flag, hour, minute, victim age, latitude, longitude, latitude and longitude rounded to 0.01° (about 1 km), victim sex, LAPD area, premises type and weapon.

**Cleaning:** victim ages of 0 or below, or above 110, are treated as missing; coordinates outside Los Angeles are treated as missing; blank text fields become `Unknown`.

**Preprocessing (shared by every model, fitted on 2020 to 2022 only):** median imputation and standard scaling for numbers; most-frequent imputation and one-hot encoding for text fields, with categories seen fewer than 50 times grouped together. This gives 385 columns, kept as a sparse matrix.

**Models:**
- **Perceptron:** 60 settings of penalty, penalty strength, learning rate and early stopping compared on 2023 ROC-AUC; class weights balance Part 1 and Part 2. Its raw scores are turned into probabilities with a sigmoid (Platt) calibration fitted on 2023.
- **Logistic regression:** regularisation strength tuned on 2023, balanced class weights.
- **Neural network (Keras):** two hidden layers of 256 and 128 ReLU units with 20% dropout and a sigmoid output (131,841 parameters), chosen from three sizes on 2023 ROC-AUC. Trained with Adam, balanced class weights and early stopping on 2023 ROC-AUC (patience 3, best weights kept).

## Side test: the weapon field

| Model | ROC-AUC with weapon | Without weapon | Change |
|---|---:|---:|---:|
| Perceptron | 0.820 | 0.700 | −0.120 |
| Logistic regression | 0.869 | 0.830 | −0.039 |
| Neural network | 0.896 | 0.861 | −0.035 |

The weapon field is filled in when an officer records and classifies the crime, so it partly hints at the answer: aggravated assault (Part 1) is told apart from simple assault (Part 2) largely by whether a weapon was used, and most property crimes have no weapon recorded. Without it the neural network still reaches 0.861, while the Perceptron falls to 0.700, so the Perceptron leans on this hint much more.

## Fairness check

![Error rates by victim sex](images/fairness_by_sex.png)

On the 2024 test year:
- For female and male victims, the neural network's overall error rates are similar (23.9% and 23.0%), but the errors differ in kind: Part 2 records with male victims are more often labelled Part 1 (false positive rate 33.3% against 15.9%), and Part 1 records with female victims are more often missed (false negative rate 30.8% against 17.3%). This follows the crime mix: the Part 1 share is 64.7% for male victims and 53.8% for female victims.
- Records with no recorded victim sex, or `X` (unknown or not a person, such as a business), are mostly Part 1 property crimes. The few Part 2 records in these groups are often labelled Part 1, far more by the Perceptron than by the neural network.
- By area, the neural network's error rate ranges from 12.6% (Mission) to 20.3% (Southwest).

These are descriptive checks on recorded data. They show where the models make different kinds of mistakes, not whether a model is fair for any particular use.

## Limitations and intended use

- The data cover crimes reported to and recorded by the LAPD, not all crime. Reporting and recording differ by crime type, place and community, and change over time.
- The 2024 test year includes a change in record mix linked to the new records system.
- The weapon field and some victim details are recorded when the crime is classified, so the models describe patterns in recorded data; they do not forecast crime.
- Victim sex is used as an input to keep the original feature set; dropping it would be a reasonable choice for any real use.
- **This project is for learning and analysis of aggregate patterns. It must not be used to make decisions about individual people, places or police deployment.**

## How to run

Requires Python 3.12 and about 4 GB of free memory.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace la_crime_perceptron_nn.ipynb
```

Or open `la_crime_perceptron_nn.ipynb` in Jupyter or VS Code and run all cells (about 8 minutes on a laptop CPU). On the first run the notebook downloads the needed columns from the LA open-data portal into `data/` (not tracked by git). It writes the charts in `images/` and the data embedded in `dashboard/index.html`.

To view the dashboard locally, open `dashboard/index.html` in a browser.

## Repository

```
la_crime_perceptron_nn.ipynb   analysis, models, side test, fairness check, dashboard export
dashboard/index.html           static interactive dashboard (data embedded)
images/                        charts used in this README
requirements.txt               pinned Python packages
data/                          downloaded data (git-ignored)
archive/v1/                    original course notebook, kept for reference (see archive/README.md)
```

## Data source and licence

Data: Los Angeles Police Department, [Crime Data from 2020 to 2024](https://data.lacity.org/Public-Safety/Crime-Data-from-2020-to-Present/2nrs-mtv8) (dataset `2nrs-mtv8`), City of Los Angeles open-data portal, released under the [CC0 1.0 public-domain dedication](https://creativecommons.org/publicdomain/zero/1.0/). The portal notes that the dataset is no longer updated and remains available for historical reference. Map tiles in the dashboard © OpenStreetMap contributors.

Code: [MIT licence](LICENSE).

## About

Began as a solo machine-learning course project (a single Perceptron notebook) and has since been rebuilt and extended by the author. The original notebook is kept in [`archive/v1/`](archive/), with a note on what changed and why.

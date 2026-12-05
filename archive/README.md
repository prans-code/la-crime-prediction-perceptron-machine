# Archive

Earlier versions of this project, kept so its development can be followed. Nothing here is maintained or used by the current notebook or dashboard.

## v1: original course notebook (October 2025 to January 2026)

`v1/046_Prangon_Perceptron.ipynb` is the notebook submitted for a machine-learning course: a calibrated Perceptron on the LAPD 2020 to present data, later extended with a Keras neural network.

What changed in the current version, and why:

- **It now runs from start to finish.** v1 stopped with an error partway through, and some later cells were never run.
- **Official data source.** v1 read the CSV from a third-party GitHub copy; the current notebook downloads it from the City of Los Angeles open-data portal and checks the record count.
- **Time-based test.** v1 used a random train/test split; the current version trains on 2020 to 2022, tunes on 2023 and tests on 2024, which is closer to how a model would be used.
- **Fairer comparison.** Added a majority-class baseline and logistic regression, a weapon-field side test, error rates by victim sex and area, and a section on the limits of police data.

The v1 results in its outputs are not comparable with the current ones because of the different split. The trained v1 model file (`models/nn_model.joblib`) is in the repository history at commit `1fae00f`.

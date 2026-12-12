# Power Plant Output Predictor

A machine learning web app that predicts the net hourly electrical output (in megawatts) of a combined-cycle power plant from four ambient conditions.

The user enters air temperature, exhaust vacuum, air pressure and relative humidity in a Streamlit form and receives the expected output with a typical error. The model is a gradient boosting regressor trained on 9,527 hourly readings.

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-gradient%20boosting-orange)
![Streamlit](https://img.shields.io/badge/app-Streamlit-red)

## Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Limitations](#limitations)
- [Tech Stack](#tech-stack)


## Features

- Single-page form: enter the four readings, press the predict button, read the result.
- Predicted power output in MW with a typical error range.
- Warning when an input lies outside the range of the training data.
- The model trains automatically on first launch if no saved model is found, and retrains if the saved model is from an older version of the code.

## Project Structure

```
power-plant-predictor/
├── app.py                 # Streamlit application
├── train.py               # Training, tuning and evaluation script
├── requirements.txt       # Python dependencies
├── src/
│   └── model.py           # Data loading, model definition, prediction helper
├── data/
│   └── power_plant.csv    # Combined Cycle Power Plant dataset
└── models/                # Created by train.py (model.joblib, metrics.json)
```

## Installation

Requires Python 3.9 or newer.

```bash
git clone https://github.com/Aditya-Sonwane/Power-Plant-Output-Predictor.git
cd power-plant-predictor

python -m venv .venv

pip install -r requirements.txt
```

## Usage

Train the model (about two minutes), then start the app:

```bash
python train.py
streamlit run app.py
```

The app opens at `http://localhost:8501`. Running `train.py` first is optional: the app trains the model itself on first launch.

### Inputs

| Field | Range in training data | Unit |
|---|---|---|
| Air temperature | 1.8 – 37.1 | °C |
| Exhaust vacuum | 25.4 – 81.6 | cm Hg |
| Air pressure | 993 – 1033 | mbar |
| Relative humidity | 25.6 – 100.2 | % |

### Output

Expected net electrical output in MW (training range 420 – 496 MW, average 454 MW).

## Dataset

Combined Cycle Power Plant dataset (Tüfekci, 2014; UCI Machine Learning Repository): hourly averages from a single plant over six years (2006 – 2011), recorded while it ran at full load.

- 9,568 rows; 41 exact duplicates are removed when loading, leaving 9,527.
- 4 input features, 1 target (net electrical output), no missing values.

## Methodology

1. **Split:** 80% training (7,621 readings) / 20% test (1,906 readings), `random_state=42`.
2. **Model:** scikit-learn `GradientBoostingRegressor`.
3. **Tuning:** 5-fold cross-validation over tree depth and minimum leaf size, selected on RMSE.
4. **Overfitting control:** each tree sees 80% of the rows (subsampling), and early stopping ends training once a held-out 15% slice stops improving (877 trees were used).
5. **Underfitting fix:** the default boosting settings (100 shallow trees) underfit, with a cross-validated R² of 0.948. Deeper trees and a larger number of trees raised it to 0.964.
6. **Evaluation:** the test set is used once. The final model is refit on all readings for the app.

## Results

Cross-validation on the training data:

| Model | R² | RMSE (MW) |
|---|---|---|
| Predict the average | 0.000 | 17.01 |
| Linear regression | 0.928 | 4.55 |
| Gradient boosting, default settings | 0.948 | 3.89 |
| Random forest | 0.959 | 3.42 |
| **Gradient boosting, tuned** | **0.964** | **3.22** |

Selected model (`max_depth=6`, `min_samples_leaf=10`):

| Split | R² | RMSE (MW) | MAE (MW) |
|---|---|---|---|
| Training | 0.986 | 2.03 | 1.45 |
| Test (1,906 readings) | 0.964 | 3.24 | 2.27 |

Training R² is only slightly above cross-validated and test R², and the test result matches cross-validation, so the model generalises. The remaining error of about 3 MW is close to what these four inputs can explain; other factors, such as equipment condition, are not in the data.

## Limitations

- **Single plant.** The data comes from one plant at full load; the model will not transfer to other plants or operating modes.
- **Out-of-range inputs.** Tree-based models do not extrapolate; values outside the ranges above give unreliable predictions.
- **Random split.** Readings from the same period can appear in both training and test sets, so the test score may be slightly optimistic compared with predicting a future period.

## Tech Stack

Python, scikit-learn, pandas, NumPy, joblib, Streamlit.


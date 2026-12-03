# Heart Failure Prediction: Exploratory Analysis & Classification

An end-to-end analysis of 918 patient records to find which clinical measurements are most associated with heart disease, followed by a leakage-safe comparison of seven classification models.

**Headline result:** a tuned Random Forest identified about **91% of patients with heart disease** on 184 unseen patients (accuracy 88%, ROC-AUC 0.935), against a 55% majority-class baseline.

For end users, hosted on streamlit: https://xy-heart-failure-prediction.streamlit.app

---

## Contents
1. [Project Overview](#project-overview)
2. [Dataset](#dataset)
3. [Approach](#approach)
4. [Key Findings from EDA](#key-findings-from-eda)
5. [Model Results](#model-results)
6. [Repository Structure](#repository-structure)
7. [How to Run](#how-to-run)
8. [Limitations](#limitations)
9. [Next Steps](#next-steps)
10. [Skills Demonstrated](#skills-demonstrated)

---

## Project Overview

**Question:** Which patient characteristics are most associated with heart disease, and how reliably can a model predict it from routine clinical measurements?

**Why it matters:** in a screening setting, missing a patient with heart disease is a costlier mistake than flagging a healthy one for further tests. For that reason the final model is judged on **recall** as well as accuracy, and models are selected using cross-validated **ROC-AUC**.

**Tools:** Python, pandas, NumPy, seaborn, matplotlib, SciPy, scikit-learn

---

## Dataset

**Source:** [Heart Failure Prediction Dataset (Kaggle, fedesoriano)](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction), a combination of several public heart disease datasets.
**Size:** 918 patients, 11 clinical features, 1 binary target (`HeartDisease`: 1 = disease, 0 = healthy).
**Balance:** about 55% of patients have heart disease, so the classes are fairly balanced and no resampling was needed.

> The dataset is not included in this repo. Download `heart.csv` from the link above and place it in a `datasets/` folder.

| Feature | Description | Type |
|---|---|---|
| `Age` | Age in years | Numeric |
| `Sex` | M / F | Categorical |
| `ChestPainType` | Typical angina, atypical angina, non-anginal pain, asymptomatic | Categorical |
| `RestingBP` | Resting blood pressure (mm Hg) | Numeric |
| `Cholesterol` | Serum cholesterol (mg/dl) | Numeric |
| `FastingBS` | Fasting blood sugar above 120 mg/dl (1) or not (0) | Binary |
| `RestingECG` | Normal, ST-T abnormality, or left ventricular hypertrophy | Categorical |
| `MaxHR` | Maximum heart rate during a stress test (bpm) | Numeric |
| `ExerciseAngina` | Exercise-induced angina (Y / N) | Categorical |
| `Oldpeak` | ST depression during exercise relative to rest | Numeric |
| `ST_Slope` | Slope of the peak-exercise ST segment: up, flat, down | Categorical |
| `HeartDisease` | **Target** | Binary |

---

## Approach

### 1. Data cleaning
The data had no null values or duplicates, but contained **hidden missing values**: 172 patients had a cholesterol of `0` and one had a resting blood pressure of `0`, both physiologically impossible.
- Removed the single invalid blood pressure record.
- Treated zero cholesterol as missing rather than dropping 19% of the data.
- Replaced coded categories (e.g. `ASY`, `ATA`) with readable labels for the EDA.

### 2. Exploratory analysis
Distributions, outlier checks (IQR rule), disease rate by category, numeric features split by outcome, age bands, a linearity check across value ranges, and multivariate views (correlations and interactions).

### 3. Leakage-safe modelling
For the EDA, missing cholesterol was filled using each outcome group's median. That is fine for charts but would leak the answer into a model, so the modelling section **restarts from the raw file** and:
- Splits **80/20 (stratified, seed 42) before** any value-learning step: 733 training and 184 test patients.
- Wraps preprocessing in a scikit-learn `Pipeline`, so it is fitted on training data only and re-fitted inside every cross-validation fold:
  - median imputation for cholesterol, plus a flag column marking which values were missing
  - standard scaling for numeric features
  - one-hot encoding for categorical features (avoiding a false ordering that numeric codes would imply)
- Ranks feature relevance with chi-squared (categorical) and ANOVA (numeric) tests on the training set only.
- Compares models with **5-fold stratified cross-validation** on the training set, against a no-skill baseline.
- Tunes the best model with a grid search, then evaluates it **once** on the held-out test set.

---

## Key Findings from EDA

- **Balanced outcome:** roughly 55% of patients have heart disease, so accuracy is a fair metric.
- **Exercise response and chest pain are the strongest categorical signals.** By chi-squared score, `ST_Slope` ranked first, followed by `ChestPainType` and `ExerciseAngina`. Asymptomatic chest pain was the largest group (496 patients) and carried a markedly higher disease rate than the other types, so *no chest pain symptoms* is not reassuring in this dataset.
- **`MaxHR`, `Oldpeak` and `Age` are the strongest numeric features** (highest ANOVA F-scores). Patients with disease tend to be older, reach a lower peak heart rate, and show greater ST depression.
- **Men show a much higher disease rate than women**, though women make up only about a fifth of the data, so female results are less certain.
- **`Cholesterol` and `RestingBP` are weak predictors.** Cholesterol was not statistically significant (ANOVA p = 0.19), though this is partly because 19% of its values were imputed. `RestingECG` was the weakest categorical feature.
- **Outliers were kept.** The IQR rule flagged 27 `RestingBP` readings (2.9%), 41 `Cholesterol` readings (4.5%) and 16 `Oldpeak` readings (1.7%). These are clinically plausible values, and the dataset is small.

---

## Model Results

### Cross-validation on the training set (model selection)

| Model | Accuracy | Recall | ROC-AUC |
|---|---|---|---|
| **Random Forest** | **86.9%** | **91.1%** | **93.4%** |
| Logistic Regression | 86.1% | 89.6% | 92.4% |
| SVM (linear) | 86.0% | 90.1% | 92.1% |
| Gradient Boosting | 85.9% | 87.9% | 93.3% |
| K-Nearest Neighbors | 84.6% | 88.4% | 90.7% |
| Decision Tree | 79.8% | 82.7% | 89.3% |
| *Baseline (majority class)* | *55.3%* | *100%\** | *50.0%* |

*\*The baseline predicts "disease" for everyone, so it catches every sick patient while flagging every healthy one. Its recall is not a strength.*

The top four models sit within roughly two accuracy points of each other, which is within the fold-to-fold noise (about ±3 points) of a dataset this size. Logistic Regression, a simple and explainable model, stays close to the ensembles, suggesting that many feature-outcome relationships are fairly smooth. The single Decision Tree is the weakest, showing the benefit of averaging many trees.

### Final test set (184 unseen patients)

| Model | Accuracy | Recall | ROC-AUC |
|---|---|---|---|
| **Random Forest (tuned)** | **88%** | **91%** | **0.935** |
| Random Forest (default) | 89% | 92% | 0.938 |
| Logistic Regression | 88% | 91% | 0.934 |
| Gradient Boosting | 87% | 88% | 0.930 |

**Tuning:** a grid search over tree count, depth and leaf size moved cross-validated AUC only from 93.4% to 93.5%, and the default settings scored about the same on the test set. The defaults were already near-optimal, and with 184 test patients, one misclassification shifts accuracy by about half a point, so differences between these models are within noise.

**Errors:** the tuned model caught about 91% of the 102 patients with heart disease (roughly 9 missed) and cleared about 84% of the 82 healthy patients, so it leans towards flagging patients, which is the safer direction in a screening context.

---

## Repository Structure

```
├── heartFailure_EDA.ipynb    # Full analysis: cleaning, EDA, modelling
├── datasets/
│   └── heart.csv             # Not included, download from Kaggle
├── images/                   # Key charts used in this README
├── requirements.txt
└── README.md
```

---

## How to Run

```bash
git clone <your-repo-url>
cd <your-repo-name>
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook heartFailure_EDA.ipynb
```

Place `heart.csv` in `datasets/` first, then run all cells.

**`requirements.txt`**
```
pandas
numpy
matplotlib
seaborn
scipy
scikit-learn
jupyter
```

---

## Limitations

- About 900 patients from a pooled dataset, with women making up roughly a fifth of records, so performance for women is less certain.
- A single 184-patient test split gives noisy estimates, and there is no external validation.
- 172 cholesterol values were missing and imputed, which limits what can be concluded about that feature.
- This is an analytical exercise, not a clinically validated tool.

---

## Next Steps

- Add permutation feature importance to confirm which features the model relies on, and compare against the EDA.
- Adjust the decision threshold to trade precision for higher recall.
- Build a Streamlit app or dashboard to explore risk by patient profile.
- Validate on an independent dataset.

---

## Notes 

- Detecting and handling hidden missing values
- Exploratory data analysis and data storytelling
- Statistical feature testing (chi-squared, ANOVA)
- Preventing data leakage with train/test splitting and scikit-learn pipelines
- Model comparison with cross-validation, tuning, and metric selection to fit the problem (recall vs accuracy)
- Honest reporting of limitations and uncertainty

---

# Hospital Appointment No-Show Prediction
### appointment-noshow-ml — End-to-End ML Pipeline

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/LightGBM-CatBoost-orange" />
  <img src="https://img.shields.io/badge/XGBoost-Ensemble-green" />
  <img src="https://img.shields.io/badge/Optuna-Hyperparameter%20Tuning-purple" />
  <img src="https://img.shields.io/badge/Metric-PR--AUC-red" />
  <img src="https://img.shields.io/badge/License-MIT-lightgrey" />
  <img src="https://img.shields.io/badge/Result-Top%2010%20%2F%2084%20teams-gold" />
</p>

> **Predicting whether a patient will miss a hospital appointment** using a 6-stage modular ML pipeline with 150+ engineered features, hierarchical cold-start handling, Optuna-tuned ensemble of 15 models (LightGBM × CatBoost × XGBoost, 5 seeds each), and rank-averaging for final submission.
>
> **Final result: Top 10 out of 84 teams — Private PR-AUC: 0.5097** · [Full results →](pipeline/RESULTS.md)

---

## Table of Contents

- [Problem Statement](#-problem-statement)
- [Key Highlights](#-key-highlights)
- [Pipeline Architecture](#-pipeline-architecture)
- [Dataset](#-dataset)
- [Feature Engineering](#-feature-engineering)
- [Modeling & Optimization](#-modeling--optimization)
- [Ensemble Strategy](#-ensemble-strategy)
- [Repository Structure](#-repository-structure)
- [Quick Start](#-quick-start)
- [Notebooks Guide](#-notebooks-guide)
- [Technical Report](#-technical-report)

---

## Problem Statement

Hospital appointment no-shows are a major operational challenge — empty slots cannot be reassigned last-minute, reducing clinic utilization and patient access. This project builds a **binary classification model** (no-show: 1 / attended: 0) that can be used for proactive intervention (SMS reminders, follow-up calls) before the appointment date.

**Key challenges:**
- **Class imbalance** (~12–15% no-show rate) → optimized for PR-AUC, not accuracy
- **Cold-start clinics** → ~15–20% of test clinics never appear in training data
- **Temporal shift** → model must generalize to future months, not just held-out random rows
- **Target leakage** → several raw features can encode future information if not handled carefully

---

## Key Highlights

| Aspect | Detail |
|--------|--------|
| **Training Records** | 200,000 appointments (Jan–Sep 2025) |
| **Test Records** | 80,000 appointments |
| **Engineered Features** | 150–170 (filtered down to 25–38 high-signal features) |
| **Strongest Feature** | 4-way compound target encoding (r = 0.349 with target) |
| **Ensemble** | 3 models × 5 seeds = 15 total models, rank-averaged |
| **Validation Strategy** | Chronological time-split + expanding window CV |
| **Hyperparameter Tuning** | Optuna (60–80 trials per model, PR-AUC objective) |
| **Cold-Start Handling** | Hierarchical target encoding: Clinic → Specialty → Area → Global |
| **Leakage Prevention** | `shift(1)` in patient history, K-Fold OOF target encoding, temporal splits |

---

## Pipeline Architecture

```
Raw Data (4 CSV files)
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 1 · Data Integration & Cleaning                      │
│  data_loader.py                                             │
│  • LEFT JOIN: appointments ← patients ← clinics             │
│  • Lead-time leakage check (booking_dt ≤ appointment_dt)    │
│  • SMS logic: flag missing reminders, fill lead hours       │
│  • Memory downcast: float64→float32, int64→int32            │
└─────────────────┬───────────────────────────────────────────┘
                  │  stage1/train_base.parquet
                  ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 2 · Temporal Split & Adversarial Validation          │
│  utils/validation.py                                        │
│  • Chronological split: Train (Jan–Sep) / Val (Oct)         │
│  • Adversarial validation: detect train↔test shift (AUC<0.7)│
│  • Expanding window cross-validation setup                   │
└─────────────────┬───────────────────────────────────────────┘
                  │  stage2/sub_train.parquet + sub_val.parquet
                  ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 3 · Advanced Feature Engineering                     │
│  feature_engineering.py                                     │
│  • Cyclic temporal encoding (sin/cos for hour, dow)         │
│  • Hierarchical target encoding (cold-start safe)           │
│  • Patient history aggregations (expanding + shift(1))      │
│  • 4-way compound target encodings (5-Fold OOF)             │
│  • Bayesian smoothed priors, risk score, SMS timing ratio   │
│  • Multi-level TEs, deep aggregations, interactions         │
│  → Produces 150–170 features                                │
└─────────────────┬───────────────────────────────────────────┘
                  │  stage3/sub_train_fe.parquet
                  ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 4 · Statistical Feature Filtering                    │
│  utils/statistical_tests.py                                 │
│  • Drop zero-variance features                              │
│  • Pearson correlation filter (threshold: 0.90)             │
│  • Information Value / Weight of Evidence (IV > 0.02)       │
│  • Variance Inflation Factor (VIF < 10)                     │
│  • Univariate AUC filter (AUC > 0.515)                      │
│  → Retains 25–38 high-signal features                       │
└─────────────────┬───────────────────────────────────────────┘
                  │  stage4/final_feature_list.json
                  ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 5 · Hyperparameter Optimization & Calibration        │
│  model_trainer.py + 06_optuna_tuning.ipynb                  │
│  • Optuna: 60–80 trials per model (Bayesian search)         │
│  • Objective: PR-AUC on expanding-window CV                 │
│  • Models: LightGBM, CatBoost, XGBoost                      │
│  • Probability calibration: Isotonic Regression             │
└─────────────────┬───────────────────────────────────────────┘
                  │  stage5/best_params_*.json + OOF predictions
                  ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 6 · Final Training & Rank-Averaging Ensemble         │
│  engine.py + 07_kaggle_submission.ipynb                     │
│  • Full 10-month retrain per model                          │
│  • 3 models × 5 seeds = 15 model instances                 │
│  • Rank averaging (robust to outliers, equal model votes)   │
│  → stage6/submission.csv                                    │
└─────────────────────────────────────────────────────────────┘
```

---

## Dataset

Four relational CSV tables provided:

| File | Records | Description |
|------|---------|-------------|
| `appointments_train.csv` | 200,000 | Labeled appointments (Jan–Sep 2025) |
| `appointments_test.csv` | 80,000 | Unlabeled appointments (for submission) |
| `patients.csv` | 30,000 | Patient demographics lookup table |
| `clinics.csv` | 36 | Clinic metadata lookup table |

**Key raw features include:** lead time (hours), booking channel, appointment type, distance (km), SMS sent flag, clinic load ratio, patient socioeconomic score, prior no-show history, and more. See [`pipeline/raw_data/colums_descriptions.txt`](pipeline/raw_data/colums_descriptions.txt) for the full data dictionary.

> **Note:** Raw data files are not committed to this repository. Download them and place them in `pipeline/raw_data/`.

---

## Feature Engineering

Feature engineering is the backbone of this project. Starting from ~25 raw columns, **150–170 features** are created across 12 engineering functions:

### 1. Cyclic Temporal Encoding
Hour-of-day and day-of-week are encoded as sine/cosine pairs, preserving circular continuity (e.g. 23:59 → 00:00 is a small change, not a large one).

### 2. Hierarchical Clinic Target Encoding *(Cold-Start Resistant)*
```
Known clinic    →  use clinic-level no-show rate
Unknown clinic  →  fall back to specialty average
Unknown specialty → fall back to area average
Unknown area    →  fall back to global mean
```
This 4-level hierarchy ensures every test clinic gets a meaningful signal, even if it never appeared in training.

### 3. Leakage-Free Patient History
Patient behavioral statistics (avg lead time, total SMS received, etc.) are computed using `expanding().mean().shift(1)` — the current appointment is always excluded from its own feature calculation.

### 4. Compound Target Encodings *(Strongest Signal)*
Four-way interaction encodings created with **5-Fold Out-of-Fold** (OOF) to prevent leakage:

| Combination | Pearson r with Target |
|-------------|----------------------|
| `appointment_type × sms_sent × lead_bucket × distance_bucket` | **0.349** |
| `appointment_type × sms_sent × lead4_bucket` | 0.320 |
| `appointment_type × sms_sent × lead3_bucket` | 0.314 |
| `sms_sent × lead_bucket × distance_bucket` | 0.279 |

### 5. Composite Risk Score
A handcrafted weighted sum of 10 binary risk flags:

```python
risk_score = (
    no_sms          * 2.1 +   # No reminder sent
    is_new_patient  * 2.2 +   # First-time appointment
    long_lead_time  * 1.5 +   # Booked 7+ days ahead
    no_phone        * 1.4 +   # No phone on record
    far_distance    * 1.4 +   # Lives far from clinic
    high_clinic_load* 1.1 +   # Clinic is overloaded
    long_wait_est   * 1.1 +   # Long estimated wait
    web_booking     * 0.9 +   # Booked via web
    low_ses         * 0.6 +   # Low socioeconomic score
    young_patient   * 0.5     # Under 25 years old
)
# Correlation with target: r = 0.283
```

### 6. Other Techniques
- **Bayesian smoothed no-show prior** (regularization with k=3)
- **SMS timing ratio**: `sms_lead_hours / (lead_time_hours + 1)` (r = 0.158)
- **Multi-level target encodings** (specialty × dow, area × hour, etc.)
- **Log-transformed features** (distance_log, lead_time_log)
- **Deep aggregations** per clinic and patient (mean, std, max)

### Feature Filtering Pipeline (Stage 4)
150–170 features → 25–38 final features through:
1. Zero-variance drop
2. Pearson correlation filter (> 0.90)
3. **Information Value** / Weight of Evidence (WoE) — IV threshold: 0.02
4. **Variance Inflation Factor** (VIF < 10)
5. Univariate AUC (> 0.515)

---

## Modeling & Optimization

### Models
Three gradient boosting frameworks are used for their complementary strengths:

| Model | Strength |
|-------|----------|
| **LightGBM** | Fast training, handles variance well, leaf-wise growth |
| **CatBoost** | Native categorical handling, symmetric trees, robust |
| **XGBoost** | Strict split logic, explicit NaN handling |

### Hyperparameter Optimization
Each model is tuned with **Optuna** (Bayesian optimization):
- **60–80 trials** per model
- **Objective:** maximize PR-AUC
- **Cross-validation:** 4-fold expanding window (temporal)
- Best parameters saved to `stage5/best_params_*.json`

### Probability Calibration
Raw model outputs are calibrated with **Isotonic Regression** to ensure predicted probabilities are properly calibrated (predicted 20% ≈ actual 20% frequency).

### Validation Strategy
```
Jan ──── Feb ──── ... ──── Sep  |  Oct
         TRAIN (sub-train)      |  VALIDATION

Expanding Window CV (4 folds):
  Fold 1: Train Jan-Mar   → Val Apr
  Fold 2: Train Jan-Jun   → Val Jul
  Fold 3: Train Jan-Aug   → Val Sep
  Fold 4: Train Jan-Sep   → Val Oct
```

Adversarial validation (Random Forest classifier distinguishing train vs. test) confirms distribution similarity (AUC < 0.70 threshold).

---

## Ensemble Strategy

**Rank Averaging** across 15 model instances (3 models × 5 random seeds):

```
Model 1 predictions → ranks [0..N]
Model 2 predictions → ranks [0..N]
...
Model 15 predictions → ranks [0..N]
                        ↓
          Average ranks → normalize → submission.csv
```

Why rank averaging over probability averaging?
- More robust to outliers and overconfident models
- Each model gets equal "voting weight"
- Reduces sensitivity to probability scale differences across model families

---

## Repository Structure

```
appointment-noshow-ml/
│
├── README.md                          ← You are here
├── .gitignore
├── LICENSE
│
├── pipeline/                          ← Production pipeline
│   ├── requirements.txt               ← pip dependencies
│   ├── pipeline.txt                   ← Stage-by-stage execution map
│   ├── TECHNICAL_REPORT.md            ← Deep-dive technical documentation
│   │
│   ├── scripts/                       ← Core Python modules
│   │   ├── config.py                  ← Paths, constants, date splits
│   │   ├── data_loader.py             ← Stage 1: integration & cleaning
│   │   ├── feature_engineering.py     ← Stage 3: 150+ feature creation
│   │   ├── model_trainer.py           ← Stage 5: training & tuning wrapper
│   │   ├── engine.py                  ← Stage 6: orchestration & ensemble
│   │   └── utils/
│   │       ├── metrics.py             ← PR-AUC, rank averaging
│   │       ├── validation.py          ← Time-split CV, adversarial validation
│   │       ├── statistical_tests.py   ← WoE, IV, VIF filtering
│   │       └── plotting.py            ← Diagnostic visualizations
│   │
│   ├── notebooks/                     ← Stage-by-stage analytical notebooks
│   │   ├── 01_eda_and_data_validation.ipynb      ← Stages 1–2
│   │   ├── 02_feature_engineering_pipeline.ipynb ← Stages 3–4
│   │   ├── 03_model_calibration_and_ensemble.ipynb
│   │   ├── 04_enhanced_feature_engineering_v2.ipynb
│   │   ├── 05_hyperparameter_tuning_optuna.ipynb ← Stage 5
│   │   ├── 06_final_ensemble_submission.ipynb    ← Stage 6
│   │   └── 07_kaggle_submission.ipynb            ← Kaggle-formatted kernel
│   │
│   ├── raw_data/                      ← [gitignored] Input CSVs
│   ├── processed_data/                ← [gitignored] Parquet outputs per stage
│   ├── models/                        ← [gitignored] Serialized model artifacts
│   └── logs/                          ← [gitignored] Execution logs
│
└── notebooks/                         ← Competition iteration history (v1 → v6)
    ├── v1_baseline_ensemble.ipynb     ← Baseline: LGB+CB+XGB, 76 features
    ├── v2_7seeds_compound_te.ipynb    ← +7 seeds, compound target encodings
    ├── v3_stacking_logistic_meta.ipynb
    ├── v4_diverse_hyperparams_optuna.ipynb
    ├── v5_pseudo_labeling_attempt.ipynb
    └── v6_final_catboost_top10.ipynb  ← Top 10 winning submission
```

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/appointment-noshow-ml.git
cd appointment-noshow-ml
```

### 2. Set up the environment

```bash
cd pipeline
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Add the data

Place the CSV files in:

```
pipeline/raw_data/
├── appointments_train.csv
├── appointments_test.csv
├── patients.csv
├── clinics.csv
└── sample_submission.csv
```

### 4. Run the pipeline

**Option A — Script (recommended):**
```bash
cd pipeline

# Run Stage 6 (final ensemble inference, requires Stage 1-5 outputs):
python scripts/engine.py

# Run Stages 5+6 from scratch (Optuna tuning + multi-seed + submission):
python scripts/run_ensemble.py
```

**Option B — Notebooks (step-by-step):**
```
pipeline/notebooks/01_eda_and_data_validation.ipynb     → Stages 1–2
pipeline/notebooks/02_feature_engineering_pipeline.ipynb → Stages 3–4
pipeline/notebooks/05_hyperparameter_tuning_optuna.ipynb → Stage 5
pipeline/notebooks/06_final_ensemble_submission.ipynb    → Stage 6
```

See [`pipeline/pipeline.txt`](pipeline/pipeline.txt) for the full execution map and script reference.

---

## Notebooks Guide

| Notebook | Stage | Description |
|----------|-------|-------------|
| `01_eda_and_data_validation.ipynb` | 1–2 | Data loading, joins, missing values, adversarial validation (AUC=0.50) |
| `02_feature_engineering_pipeline.ipynb` | 3–4 | Full 150+ feature pipeline + WoE/IV/VIF statistical filtering |
| `03_model_calibration_and_ensemble.ipynb` | 5 | Probability calibration, reliability curves, ensemble stability |
| `04_enhanced_feature_engineering_v2.ipynb` | 3–4 | Compound TEs (r=0.349), risk score (r=0.283), Bayesian prior |
| `05_hyperparameter_tuning_optuna.ipynb` | 5 | Optuna search (80 trials), LightGBM optimization |
| `06_final_ensemble_submission.ipynb` | 6 | 15-model ensemble (3×5 seeds), rank averaging, final predictions |

**Note on the two `notebooks/` directories:**
- `pipeline/notebooks/` — the production notebooks, one per stage (01 → 07), used to run the current pipeline
- `notebooks/` (root) — the competition development history (v1 → v6), showing the iterative journey from a monolithic script to the final modular architecture

---

## Technical Report

A detailed deep-dive is available in [`pipeline/TECHNICAL_REPORT.md`](pipeline/TECHNICAL_REPORT.md), covering:

- Mathematical formulation of each feature engineering technique
- Leakage prevention mechanisms at each stage
- Cold-start problem framing and hierarchical encoding derivation
- Compound target encoding rationale (K-Fold OOF)
- Optuna search space design
- Rank averaging vs. probability averaging trade-offs
- Notebook generation history (V1 → V6 → Modular)

---

## Dependencies

| Library | Purpose |
|---------|---------|
| `pandas`, `numpy` | Data manipulation |
| `pyarrow` | Parquet I/O (fast intermediate storage) |
| `lightgbm`, `xgboost`, `catboost` | Gradient boosting models |
| `optuna` | Bayesian hyperparameter optimization |
| `scikit-learn` | CV, calibration, metrics |
| `category_encoders` | Target encoding utilities |
| `scipy` | Statistical tests |
| `matplotlib`, `seaborn` | Visualization |
| `joblib` | Model serialization |

---

## License

MIT License. See [LICENSE](LICENSE) for details.

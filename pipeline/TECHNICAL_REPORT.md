# Technical Report — Hospital Appointment No-Show Prediction

End-to-end architecture, module-level documentation, and the mathematical
rationale behind every design decision in this ML pipeline.

---

## 1. Project Architecture

The project is structured as a **6-stage modular pipeline**, where each stage
has a clearly defined input contract, processing logic, and output artifact.

```
Raw Data (4 CSV files)
    │
    ▼ Stage 1 — Data Integration & Cleaning
    │   scripts/data_loader.py
    │   → processed_data/stage1/
    │
    ▼ Stage 2 — Time-Split & Adversarial Validation
    │   scripts/utils/validation.py
    │   → processed_data/stage2/
    │
    ▼ Stage 3 — Feature Engineering (150+ features)
    │   scripts/feature_engineering.py
    │   → processed_data/stage3/
    │
    ▼ Stage 4 — Statistical Feature Filtering
    │   scripts/utils/statistical_tests.py
    │   → processed_data/stage4/  (25–38 features retained)
    │
    ▼ Stage 5 — Optuna Tuning + Multi-Seed Training
    │   scripts/run_ensemble.py  (canonical)
    │   → processed_data/stage5/
    │
    ▼ Stage 6 — Final Ensemble Inference
        scripts/engine.py
        → processed_data/stage6/submission.csv
```

The two development tracks (experimental Kaggle notebooks vs. production
pipeline) are both preserved in this repository:

- `notebooks/` (root) — iterative competition history (v1 → v6)
- `pipeline/notebooks/` — stage-by-stage analytical notebooks (01 → 07)
- `pipeline/scripts/` — production-ready Python modules

---

## 2. Stage 1 — Data Integration & Cleaning

**Module:** `scripts/data_loader.py`

Merges the four relational CSV tables into a single flat DataFrame and
applies data quality fixes before any feature engineering begins.

### `merge_with_lookups(df, patients_df, clinics_df)`
Left joins the appointment table on `patient_id` and `clinic_id` to attach
patient demographics and clinic metadata. Left join ensures no appointment
records are dropped even if lookup data is missing.

### `handle_lead_time_leakage(df)`
**Leakage fix:** If `booking_datetime > appointment_datetime` (a data entry
error), `lead_time_hours` is capped at 0. This prevents future information
from leaking into model features.

### `process_sms_logic(df)`
When `sms_sent == 0`, sets `sms_lead_hours = -1` and raises a flag column
`sms_is_missing = 1`. This encodes the absence of SMS as a learnable signal
rather than leaving it as a zero that could be conflated with a legitimate value.

### `downcast_memory(df)`
Downcasts `float64 → float32` and `int64 → int32`. Reduces memory footprint
by ~40%, which is critical when running 150+ feature engineering operations
on datasets up to 300K rows.

---

## 3. Stage 2 — Time-Split & Adversarial Validation

**Module:** `scripts/utils/validation.py`

### Chronological Split
Data is split by `appointment_datetime`, not randomly:
- **Sub-train:** January – September 2025
- **Validation:** October 2025

Random splits are avoided because they would allow the model to "see the
future" — a patient's later appointments could appear in training data while
an earlier one is in validation, inflating performance metrics.

### Adversarial Validation
A binary classifier is trained to distinguish train rows from test rows.
If this classifier achieves AUC > 0.70, it indicates meaningful distribution
shift between train and test, warranting additional feature alignment steps.
In our dataset, adversarial AUC ≈ 0.50, confirming a stable distribution —
no adversarial correction was required.

---

## 4. Stage 3 — Feature Engineering

**Module:** `scripts/feature_engineering.py`

The core of the pipeline. 150+ features are derived from the raw 18-column
dataset using five complementary strategies.

### 4.1 Cyclic Temporal Encoding — `create_temporal_features`

Hour-of-day and day-of-week are encoded as sine/cosine pairs instead of raw
integers. This ensures continuity at boundaries (e.g., 23:00 → 00:00):

```
hour_sin = sin(2π × hour / 24)
hour_cos = cos(2π × hour / 24)
dow_sin  = sin(2π × day_of_week / 7)
dow_cos  = cos(2π × day_of_week / 7)
```

Without cyclic encoding, tree models treat hour=23 and hour=0 as maximally
different, when they are temporally adjacent.

### 4.2 Hierarchical Clinic Target Encoding — `apply_hierarchical_clinic_encoding`

Solves the cold-start problem for clinics that appear in the test set but
not in training. A 4-level fallback chain is applied:

```
Known clinic     →  clinic-level no-show rate
Unknown clinic   →  specialty-level average
Unknown specialty →  area-level average
Unknown area     →  global mean
```

This guarantees every test appointment receives a meaningful clinic signal,
even for brand-new facilities.

### 4.3 Patient Behavioral History — `create_patient_history_aggregations`

Patient-level aggregates (average lead time, total SMS received, appointment
count) are computed using `shift(1).expanding()` to prevent target leakage:

```python
df['patient_avg_lead_time'] = group['lead_time_hours'].transform(
    lambda x: x.shift(1).expanding().mean()
)
```

`shift(1)` ensures only appointments *prior* to the current one are included
in the rolling statistic. Without this, the current appointment's label
would influence the feature derived from it.

### 4.4 Composite Risk Score — `create_report_proven_features`

A hand-crafted composite signal aggregating 10 binary risk indicators with
empirically tuned weights:

```
risk_score = (sms_not_sent × 2.1)
           + (first_appointment × 2.2)
           + (very_long_lead_time × 1.5)
           + (no_phone × 1.4)
           + (low_ses_score × 0.6)
           + ...
```

This feature achieved **r = 0.283** Pearson correlation with the target,
making it one of the top individual predictors.

### 4.5 Compound Target Encodings — `create_compound_target_encodings`

3-way interaction target encodings computed via 5-fold OOF to prevent
overfitting. The best-performing interaction:

```
compound_te_tsl3_at = KFold-TE(time_slot_3 × appointment_type)
→ Pearson r = 0.349 with label_noshow
```

OOF (Out-Of-Fold) encoding ensures the model sees holdout target statistics
during training rather than in-sample means, which would cause overfitting.

---

## 5. Stage 4 — Statistical Feature Filtering

**Module:** `scripts/utils/statistical_tests.py`

The 167+ engineered features are filtered through a four-step statistical
pipeline before being passed to model training.

| Filter | Threshold | Purpose |
|--------|-----------|---------|
| Zero Variance | var = 0 | Remove constant columns |
| VIF (Variance Inflation Factor) | VIF < 10 | Remove multicollinear features |
| Information Value (IV / WoE) | IV > 0.02 | Remove weak predictors |
| Univariate AUC | AUC > 0.515 | Remove features with no individual signal |

The retained feature list (25–38 features) is saved to
`processed_data/stage4/final_feature_list.json` for reproducibility.

---

## 6. Stage 5 — Hyperparameter Optimization

**Module:** `scripts/run_ensemble.py`, `scripts/run_optuna.py`

### Optuna (Bayesian Optimization)
All three models are tuned using Optuna's TPE (Tree-structured Parzen
Estimator) sampler, which explores the hyperparameter space more efficiently
than grid search by building a probabilistic model of promising regions.

Objective: maximize 5-fold stratified cross-validation PR-AUC.

**Best parameters found (CatBoost — winning submission):**
```
learning_rate = 0.0244
depth         = 5
iterations    = 600
```

### Multi-Seed Training
Each model is trained with 5 different random seeds
`[42, 123, 456, 789, 2026]`. Predictions are averaged before rank-averaging
to reduce variance from random initialization.

---

## 7. Stage 6 — Ensemble Strategy

**Module:** `scripts/engine.py`

### Rank Averaging
Final predictions are produced by weighted rank averaging across the three
models, not by averaging raw probabilities:

```python
ranked = [rankdata(p) / n for p in [lgb_preds, cb_preds, xgb_preds]]
ensemble = 0.50 × ranked_lgb + 0.45 × ranked_cb + 0.05 × ranked_xgb
```

Rank averaging is more robust than probability averaging because it:
- Normalizes the output scale of each model independently
- Is invariant to monotonic transformations of individual model outputs
- Reduces sensitivity to miscalibrated probability estimates

### Why These Three Models?
Each model captures a different aspect of the data:

| Model | Strength in this problem |
|-------|--------------------------|
| LightGBM | Fast gradient boosting on numeric features |
| CatBoost | Native handling of high-cardinality categoricals (clinic, specialty) |
| XGBoost | Robust handling of missing values and sparse features |

Low inter-model Spearman correlation (< 0.85) between LGB and XGB predictions
confirmed ensemble diversity, justifying the combined approach.

---

## 8. Leakage Prevention Summary

Leakage prevention was applied at every stage:

| Stage | Mechanism |
|-------|-----------|
| Stage 1 | `lead_time_hours` capped at 0 when booking > appointment |
| Stage 2 | Chronological train/val split (no random shuffling) |
| Stage 3 | `shift(1).expanding()` for all patient history features |
| Stage 3 | KFold OOF encoding for all target encodings |
| Stage 5 | Validation set never seen during Optuna parameter search |

---

## 9. Key Results

| Metric | Value |
|--------|-------|
| Final Private PR-AUC | **0.5097** |
| Final Public PR-AUC | 0.5198 |
| Competition Rank | **Top 10 / 84 teams** |
| Features after filtering | 25–38 (from 167+) |
| Models in ensemble | 3 × 5 seeds = 15 models |
| Best single model | CatBoost (val PR-AUC: 0.4921) |
| Best ensemble | Rank avg, weights 0.50/0.45/0.05 |

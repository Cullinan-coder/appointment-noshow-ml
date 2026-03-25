# Competition Results

## Final Standing

> **Top 10 — Final Leaderboard** (9th place out of 84 entries)

The competition used PR-AUC (Precision-Recall Area Under Curve) as the primary metric,
evaluated on the private test set (70% of test data held back until finals).

---

## Submission History

| # | Submission | Technique | Public PR-AUC | Private PR-AUC |
|---|-----------|-----------|:-------------:|:--------------:|
| 1 | SarData Version 0 | Baseline: LGB+CB+XGB (5 seeds), 76 features, target encodings | 0.5198 | 0.5074 |
| 2 | SarData Version 0.1 | +7 seeds, compound TEs, risk score | 0.5193 | 0.5074 |
| 3 | SarData Version 0.2 | +simple stacking (LogReg meta-learner) | 0.5161 | 0.5070 |
| 4 | SarData Version 0.3 | +diverse hyperparams (Optuna), multi-seed | 0.5198 | 0.5074 |
| 5 | SarData Final v3 | LGB+CB+XGB ensemble + pseudo-labeling (v1) | 0.2440 | 0.2414 ⚠️ |
| 6 | SarData Final v4 | Pseudo-labeling corrected + Optuna tuning | 0.5031 | 0.4659 |
| 7 | submission_CatBoost_ValSplit_Final | CatBoost: val-split training, calibration | 0.5145 | 0.5067 |
| 8 | submission_CatBoost_ValSplit_V2 | — | — | ❌ Error |
| 9 | submission_CatBoost_ValSplit_V3 | CatBoost V3: tuned depth/lr | 0.5196 | 0.5066 |
| 10 | submission_CatBoost_FullTrain | CatBoost: full train (no val split) | 0.5021 | 0.5029 |
| 11 | **submission_CatBoost_ValSplit_V4** ⭐ | **CatBoost V4: final tuned params** | **0.5198** | **0.5097** |

⭐ = Selected for final evaluation (best private score)
⚠️ = Pseudo-labeling misconfiguration caused score collapse

---

## What Drove the Best Score

### Submission 11 — CatBoost ValSplit V4 (Private: 0.5097)

**Model:** CatBoost with validation-split training strategy
**Key hyperparameters:** `lr=0.0244`, `depth=5`, `iterations=600`

**Critical features (by importance):**
1. `compound_te_tsl3_at` — 3-way interaction: time-slot × appointment type (r=0.349)
2. `risk_score` — composite: lead_time + TE + prior no-shows (r=0.283)
3. `te_clinic` — hierarchical clinic-level target encoding (4-level fallback)
4. `lead_time_hours` — booking-to-appointment gap
5. `prior_noshow_rate` — patient historical no-show rate (KFold-smoothed)

**What did NOT work:**
- Pseudo-labeling (version 5–6): caused severe score collapse (0.52 → 0.24)
- Full train without validation split: worse generalization (0.5029 private)
- Simple stacking with LogReg meta-learner: minimal improvement over raw ensemble

---

## Score Progression

```
Public PR-AUC
0.52 |          ●      ●           ●                               ●
0.51 |    ●      ●                        ●
0.50 |                                          ●        ●
0.49 |
...  |              ⚠️(pseudo)
0.24 |                   ⚠️

     V0   V0.1  V0.2  V0.3  Final V3  Final V4  CB_Final  CB_V3  CB_Full  CB_V4
```

**Key insight:** The baseline ensemble (Version 0) already achieved ~0.5198 public PR-AUC.
All subsequent iterations refined the private score stability rather than raw public score.
The winning submission improved private score by ~0.0023 over the baseline.

---

## Model Architecture (Final Winning Submission)

```
Raw Data (30K appointments + joins)
         ↓
Feature Engineering (76 features)
├── Temporal: lead_time, hour_of_day, day_of_week, is_monday
├── Target Encodings (KFold, 15+ interactions)
│   └── te_clinic, te_area, te_appointment_type, ...
├── Compound TEs (3-way interactions)
│   └── compound_te_tsl3_at (r=0.349 with target)
└── Risk Score (composite signal, r=0.283)
         ↓
CatBoost (depth=5, lr=0.0244, iter=600)
    trained on val-split strategy
         ↓
Final Predictions (PR-AUC: 0.5097 private)
```

---

## Leaderboard Context

The competition ran with approximately **30% of training data** available during development.
The final evaluation used **100% of test data** (private leaderboard, 70% held back).

| Metric | Our Score | Context |
|--------|-----------|---------|
| Private PR-AUC | 0.5097 | Final ranking score |
| Public PR-AUC | 0.5198 | Development leaderboard |
| Final Rank | **Top 10** | Out of 84 entries |
| Baseline (random) | ~0.24 | Matches class imbalance (23.9% no-show rate) |

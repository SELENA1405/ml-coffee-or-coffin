# Models

All models use scikit-learn. Every random step uses `RANDOM_STATE = 42`, so the notebook and the app give the same numbers.

## Workflow (leakage-safe)

1. Drop redundant or derived columns (`ID`, `Caffeine_mg`, `Sleep_Quality`, `Stress_Level`). See [data.md](data.md).
2. Split 80% train / 20% test **before** any fitting (stratified for the classification targets).
3. Put scaling and one-hot encoding inside a `Pipeline`, so they are fitted on training folds only.
4. Do model selection and tuning (`GridSearchCV`) and threshold choice with 5-fold CV on the training set.
5. Use the test set once, for the final numbers.

## Main model: binary classification (`Has_Health_Issue`)

| Model | Role | Test accuracy | Test F1 |
| --- | --- | --- | --- |
| Majority-class baseline | Reference a model must beat | 0.594 | 0.000 |
| Logistic Regression | Simple linear model | 0.839 | 0.798 |
| Decision Tree (tuned) | Readable threshold rules | 0.986 | 0.983 |
| Random Forest (tuned) | Final model | 0.988 | 0.984 |

Only `Sleep_Hours`, `Age` and `BMI` matter (permutation importance). A depth-3 tree recovers three rules: sleep < 6 h, age > 50, BMI > 30.

## Evaluation: decision threshold and calibration

- **Threshold.** We take the highest threshold whose out-of-fold recall on the training set is at least 99%. For the Random Forest that is **0.35**. On the test set, missed cases drop from 25 to 3 and false alarms rise from 0 to 16.
- **Calibration.** We use a reliability diagram and the Brier score.
  - The Random Forest is accurate but under-confident: 96% of its scores fall between 0.1 and 0.9. Its scores are therefore shown as *model scores*, not probabilities.
  - Brier scores: Random Forest 0.039, Decision Tree 0.008, Logistic Regression 0.118, no-skill 0.241.

## Extension A: severity (3 classes)

None / Mild / Moderate+Severe, with `class_weight="balanced"` and macro-F1. The best model by CV is the Decision Tree, with a test macro-F1 of ≈0.97. Moderate+Severe (≈5% of people) is the hardest class.

## Extension B: regression (`Sleep_Hours` from coffee)

| Model | Test MAE (h) | Test R² |
| --- | --- | --- |
| Mean baseline | 0.962 | −0.001 |
| Linear Regression (coffee only) | 0.941 | 0.030 |
| KNN Regression (coffee only, k = 200) | 0.945 | 0.024 |
| Linear Regression (all features) | 0.940 | 0.032 |

The slope is −9.9 minutes of sleep per cup (95% bootstrap CI −10.9 to −8.8). The link is real but weak.

The two-step what-if works like this: the regression predicts sleep (plus a resampled residual), and the Random Forest then classifies the result. For a 35-year-old with BMI 24, the share flagged rises from 17% at 0 cups to 36% at 5 cups. This is an association in synthetic data, not a causal effect.

# Data

## Dataset file

The notebook and dashboard use [`dataset/synthetic_coffee_health.csv`](../dataset/synthetic_coffee_health.csv). It contains 10,000 synthetic records with coffee-related, demographic, lifestyle, and health fields. These are generated/example data, not verified observations from real people.

## Fields

| Field | Description |
| --- | --- |
| `ID` | Row identifier; the notebook excludes it from the model features. |
| `Age`, `Gender`, `Country`, `Occupation` | Demographic and work-related fields. |
| `Coffee_Intake`, `Caffeine_mg` | Coffee intake and caffeine amount as represented in the file. The unit/period for `Coffee_Intake` is not documented. |
| `Sleep_Hours`, `Sleep_Quality`, `BMI`, `Heart_Rate`, `Stress_Level`, `Physical_Activity_Hours` | Sleep, body, stress, and activity measures. |
| `Health_Issues` | A health-issues category; some records may be blank. |
| `Smoking`, `Alcohol_Consumption` | Lifestyle fields encoded as values in the data. |

The target is built from `Health_Issues`: `Has_Health_Issue` (any issue vs. `None`) and `Severity` (None / Mild / Moderate+Severe; `Severe` has only 17 rows, so it is merged with `Moderate`). The text `None` means *no health issue* and is read as a category, not a missing value. `ID`, `Caffeine_mg` (duplicate of `Coffee_Intake`), and `Sleep_Quality` / `Stress_Level` (both derived from `Sleep_Hours`) are dropped before modelling. Data are split 80/20 (stratified) before scaling and one-hot encoding, which happen inside scikit-learn pipelines to avoid leakage.

## Important limitations

- The data is synthetic and may not reflect real population health or drinking habits.
- There is no death, mortality, or survival field, and no defined “too much coffee” threshold.
- These data cannot support a prediction of early death, show that coffee causes a health outcome, or provide personal health guidance.
- Any real-world study of long-term health outcomes would need suitable real data, a clearly defined outcome and follow-up period, and careful validation.
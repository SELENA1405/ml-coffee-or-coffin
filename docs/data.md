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

The notebook splits feature rows into training and test sets, imputes missing values, scales numeric fields, and one-hot encodes categorical fields. It does not currently have a target label or a trained model.

## Important limitations

- The data is synthetic and may not reflect real population health or drinking habits.
- There is no death, mortality, or survival field, and no defined “too much coffee” threshold.
- These data cannot support a prediction of early death, show that coffee causes a health outcome, or provide personal health guidance.
- Any real-world study of long-term health outcomes would need suitable real data, a clearly defined outcome and follow-up period, and careful validation.
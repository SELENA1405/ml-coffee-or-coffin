# ML Coffee or Coffin

This project explores whether coffee and caffeine intake are associated with health patterns. The long-term question is whether drinking a lot of coffee could be harmful, possibly contributing to serious outcomes such as early death.

**The current dataset cannot answer whether coffee causes early death or predict who will die early.** It is synthetic, contains no death or mortality outcome, and does not define a threshold for “too much” coffee. Treat this as a learning project, not medical advice.

Instead, the project asks a question the data *can* answer: **can we predict whether a person has a health issue (and how severe it is) from coffee intake and lifestyle, and does coffee actually matter?**

- **Main model:** binary classification of `Has_Health_Issue` (None vs. Mild/Moderate/Severe).
- **Evaluation:** a recall-focused decision threshold (chosen by cross-validation on the training set) and a probability-calibration check.
- **Extension A:** 3-class severity (None / Mild / Moderate+Severe).
- **Extension B:** regression of `Sleep_Hours` on coffee intake, plus a two-step coffee → sleep → risk what-if.
- **Models:** majority-class baseline, Logistic Regression, Decision Tree and Random Forest (tuned with 5-fold CV); mean baseline, Linear Regression and KNN Regression for the extension.
- **Key results:**
  - Tree models reach ≈99% test accuracy using only sleep hours, age and BMI.
  - A threshold of 0.35 cuts the Random Forest's missed cases from 25 to 3, for 16 extra false alarms.
  - The Random Forest's scores are not calibrated probabilities.
  - Coffee has no direct effect. Each cup goes with ≈10 minutes less sleep, but coffee explains only ≈3% of sleep (R² ≈ 0.03).

The Streamlit app (`app.py`) presents the whole workflow: data checks, EDA, models, threshold & reliability, interpretation, and both extensions. It also has a *Try a prediction* page. The full analysis is in [`coffee_health_ml_project.ipynb`](coffee_health_ml_project.ipynb); see [`docs/model.md`](docs/model.md) for a summary of the models.

## Get started

- [Setup instructions](docs/setup.md)
- [Dataset description and limitations](docs/data.md)
- [Project notebook](coffee_health_ml_project.ipynb)

The project can be run with Docker Compose or locally. With Docker Compose, Streamlit is available at `http://localhost:8080` and JupyterLab at `http://localhost:8081`.

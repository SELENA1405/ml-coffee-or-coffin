# ML Coffee or Coffin

This project explores whether coffee and caffeine intake are associated with health patterns. The long-term question is whether drinking a lot of coffee could be harmful, possibly contributing to serious outcomes such as early death.

**The current dataset cannot answer whether coffee causes early death or predict who will die early.** It is synthetic, contains no death or mortality outcome, and does not define a threshold for “too much” coffee. Treat this as a learning project, not medical advice.

Instead, the project asks a question the data *can* answer: **can we predict whether a person has a health issue (and how severe it is) from coffee intake and lifestyle, and does coffee actually matter?**

- **Main model:** binary classification of `Has_Health_Issue` (None vs. Mild/Moderate/Severe).
- **Extension:** 3-class severity (None / Mild / Moderate+Severe).
- **Models:** majority-class baseline, Logistic Regression, Decision Tree and Random Forest (tuned with 5-fold CV).
- **Key result:** tree models reach ≈98–99% test accuracy using only sleep hours, age and BMI. Coffee looks related at first, but the link disappears once sleep is held constant (heavy coffee drinkers sleep less).

The Streamlit app (`app.py`) presents the whole workflow (data checks, EDA, models, interpretation, severity extension) and has a *Try a prediction* page. The full analysis is also in [`coffee_health_ml_project.ipynb`](coffee_health_ml_project.ipynb).

## Get started

- [Setup instructions](docs/setup.md)
- [Dataset description and limitations](docs/data.md)
- [Project notebook](coffee_health_ml_project.ipynb)

The project can be run with Docker Compose or locally. With Docker Compose, Streamlit is available at `http://localhost:8080` and JupyterLab at `http://localhost:8081`.

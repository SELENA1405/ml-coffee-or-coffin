"""
Coffee or Coffin — Streamlit dashboard for the ML final project (128-357).

Main question : can we predict whether a person has a health issue (binary)?
Extension     : can we predict how severe it is (None / Mild / Moderate+Severe)?

Run from the repository root:
    streamlit run app.py
"""
import warnings
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

warnings.filterwarnings("ignore", category=UndefinedMetricWarning)  # baseline never predicts "Yes"
alt.data_transformers.disable_max_rows()

# =========================================================================== settings
RANDOM_STATE = 42
DATA_PATH = Path(__file__).parent / "dataset" / "synthetic_coffee_health.csv"

NUMERIC_FEATURES = ["Age", "Coffee_Intake", "Sleep_Hours", "BMI", "Heart_Rate",
                    "Physical_Activity_Hours", "Smoking", "Alcohol_Consumption"]
CATEGORICAL_FEATURES = ["Gender", "Country", "Occupation"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
NUM_COLS = ["Age", "Coffee_Intake", "Caffeine_mg", "Sleep_Hours", "BMI",
            "Heart_Rate", "Physical_Activity_Hours"]
SEVERITY_LABELS = ["None", "Mild", "Moderate+Severe"]
DROPPED = {"ID": "Row number only, carries no information.",
           "Caffeine_mg": "≈ Coffee_Intake × 95 (r = 0.9998), so it duplicates Coffee_Intake.",
           "Sleep_Quality": "Just Sleep_Hours cut into bins.",
           "Stress_Level": "Maps one-to-one onto Sleep_Quality, so it is also derived from Sleep_Hours."}
LABELS = {"Age": "Age (years)", "Coffee_Intake": "Coffee (cups/day)", "Caffeine_mg": "Caffeine (mg/day)",
          "Sleep_Hours": "Sleep (hours/night)", "BMI": "BMI", "Heart_Rate": "Heart rate (bpm)",
          "Physical_Activity_Hours": "Activity (hours/week)"}

# Coffee palette
ESPRESSO, MOCHA, CARAMEL, LATTE, CREAM = "#3B2416", "#6F3B1F", "#A9744F", "#D8B892", "#F2EAE0"
ISSUE_COLORS = alt.Scale(domain=["No issue", "Issue"], range=[LATTE, MOCHA])
SEV_COLORS = alt.Scale(domain=SEVERITY_LABELS, range=[LATTE, CARAMEL, ESPRESSO])
MODEL_COLORS = alt.Scale(
    domain=["Baseline (majority)", "Logistic Regression", "Decision Tree (tuned)", "Random Forest (tuned)"],
    range=["#B9AFA6", LATTE, CARAMEL, MOCHA])

st.set_page_config(page_title="Coffee or Coffin", page_icon="☕", layout="wide")

st.markdown(f"""
<style>
.block-container {{padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1250px;}}
h1, h2, h3 {{color: {ESPRESSO}; letter-spacing: -0.01em;}}
.hero {{background: linear-gradient(135deg, {ESPRESSO} 0%, {MOCHA} 55%, {CARAMEL} 100%);
        color: #FFF8F0; padding: 2.2rem 2.4rem; border-radius: 18px; margin-bottom: 1.4rem;}}
.hero h1 {{color: #FFF8F0; margin: 0; font-size: 2.6rem;}}
.hero p {{color: #F3E3D3; font-size: 1.1rem; margin: .5rem 0 0;}}
.hero .tag {{display: inline-block; background: rgba(255,255,255,.15); border-radius: 999px;
             padding: .2rem .8rem; font-size: .8rem; margin-bottom: .8rem;}}
.page-title {{margin-bottom: .2rem;}}
.page-sub {{color: #7A6252; font-size: 1.02rem; margin-bottom: 1rem;}}
.takeaway {{border-left: 5px solid {CARAMEL}; background: {CREAM}; padding: .9rem 1.1rem;
            border-radius: 10px; margin: .3rem 0 1.2rem; line-height: 1.55;}}
.takeaway b.k {{color: {MOCHA}; display: block; font-size: .78rem; letter-spacing: .08em;
               text-transform: uppercase; margin-bottom: .25rem;}}
.card {{background: #FFFFFF; border: 1px solid #E8DCCD; border-radius: 14px; padding: 1.1rem 1.25rem;
        height: 100%; box-shadow: 0 1px 3px rgba(60,36,22,.05);}}
.card h4 {{margin: 0 0 .4rem; color: {MOCHA}; font-size: 1rem;}}
.card p, .card li {{margin: 0; color: #4A3A30; font-size: .95rem; line-height: 1.5;}}
.rule {{display: flex; align-items: center; gap: .7rem; padding: .65rem .9rem; border-radius: 10px;
        margin-bottom: .5rem; border: 1px solid #E8DCCD; background: #FFF;}}
.rule.on {{border-color: {MOCHA}; background: #F7EBDD;}}
.rule .dot {{width: 1.5rem; height: 1.5rem; border-radius: 50%; display: flex; align-items: center;
             justify-content: center; font-weight: 700; font-size: .85rem; flex-shrink: 0;}}
.rule.on .dot {{background: {MOCHA}; color: #FFF;}}
.rule.off .dot {{background: #EEE6DC; color: #9A8676;}}
.verdict {{border-radius: 14px; padding: 1.3rem 1.4rem; color: #FFF8F0;}}
.verdict .big {{font-size: 2rem; font-weight: 700; margin: .1rem 0;}}
.verdict .small {{opacity: .85; font-size: .9rem;}}
div[data-testid="stMetric"] {{background: #FFFFFF; border: 1px solid #E8DCCD; border-radius: 14px;
                              padding: 14px 18px; box-shadow: 0 1px 3px rgba(60,36,22,.05);}}
div[data-testid="stMetricLabel"] p {{color: #7A6252;}}
button[data-baseweb="tab"] p {{font-size: 1rem;}}
</style>
""", unsafe_allow_html=True)


# =========================================================================== small UI helpers
def page_header(title: str, subtitle: str):
    st.markdown(f"<h1 class='page-title'>{title}</h1><div class='page-sub'>{subtitle}</div>",
                unsafe_allow_html=True)


def takeaway(html: str, label: str = "Key takeaway"):
    st.markdown(f"<div class='takeaway'><b class='k'>{label}</b>{html}</div>", unsafe_allow_html=True)


def card(title: str, body_html: str):
    st.markdown(f"<div class='card'><h4>{title}</h4>{body_html}</div>", unsafe_allow_html=True)


def chart(c, height=None):
    c = c.configure_view(strokeWidth=0).configure_axis(
        labelColor="#5A4636", titleColor="#5A4636", gridColor="#EEE6DC", domainColor="#CDBBA8",
        labelFontSize=12, titleFontSize=12, labelLimit=260).configure_legend(labelFontSize=12, titleFontSize=12)
    if height:
        c = c.properties(height=height)
    st.altair_chart(c, use_container_width=True)


def metric_cols(spec):
    """Column config: show score columns as bars from 0 to 1."""
    return {m: st.column_config.ProgressColumn(m, min_value=0.0, max_value=1.0, format="%.3f") for m in spec}


def confusion_chart(cm: np.ndarray, labels, title: str):
    data = pd.DataFrame([(labels[i], labels[j], int(cm[i, j])) for i in range(len(labels))
                         for j in range(len(labels))], columns=["Actual", "Predicted", "Count"])
    base = alt.Chart(data).encode(
        x=alt.X("Predicted:N", sort=labels, axis=alt.Axis(labelAngle=0, orient="top")),
        y=alt.Y("Actual:N", sort=labels))
    rect = base.mark_rect(cornerRadius=4).encode(
        color=alt.Color("Count:Q", scale=alt.Scale(range=[CREAM, MOCHA]), legend=None),
        tooltip=["Actual", "Predicted", "Count"])
    text = base.mark_text(fontSize=16, fontWeight="bold").encode(
        text="Count:Q",
        color=alt.condition(alt.datum.Count > cm.max() / 2, alt.value("#FFF"), alt.value(ESPRESSO)))
    return (rect + text).properties(title=title, height=95 * len(labels))


def tree_dot(model, names) -> str:
    """Graphviz description of a fitted decision tree, in the app's colours."""
    t = model.tree_
    lines = ['digraph T {', 'graph [bgcolor="transparent", ranksep=0.35, nodesep=0.3];',
             'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, penwidth=0];',
             'edge [color="#A9744F", fontname="Helvetica", fontsize=10, fontcolor="#6F3B1F"];']
    for i in range(t.node_count):
        counts = t.value[i][0] * t.weighted_n_node_samples[i]
        n = int(t.n_node_samples[i])
        if t.children_left[i] == -1:  # leaf
            issue = counts[1] > counts[0]
            share = counts[1] / counts.sum()
            lines.append(f'n{i} [label="{"Issue" if issue else "No issue"}\\n{n:,} people · {share:.0%} with issue", '
                         f'fillcolor="{MOCHA if issue else LATTE}", fontcolor="{"#FFF8F0" if issue else ESPRESSO}"];')
        else:
            lines.append(f'n{i} [label="{names[t.feature[i]]} ≤ {t.threshold[i]:.2f}?\\n{n:,} people", '
                         f'fillcolor="{CREAM}", fontcolor="{ESPRESSO}"];')
            lines.append(f'n{i} -> n{t.children_left[i]} [label=" yes"];')
            lines.append(f'n{i} -> n{t.children_right[i]} [label=" no"];')
    lines.append("}")
    return "\n".join(lines)


# =========================================================================== data & models
@st.cache_data
def load_data() -> pd.DataFrame:
    # "None" in Health_Issues means "no health issue", so it must NOT become NaN.
    df = pd.read_csv(DATA_PATH, keep_default_na=False, na_values=[""])
    df["Has_Health_Issue"] = (df["Health_Issues"] != "None").astype(int)
    df["Status"] = df["Has_Health_Issue"].map({0: "No issue", 1: "Issue"})
    df["Severity"] = df["Health_Issues"].replace({"Moderate": "Moderate+Severe", "Severe": "Moderate+Severe"})
    return df


def make_preprocessor(scale: bool = True, num=None, cat=None) -> ColumnTransformer:
    num = NUMERIC_FEATURES if num is None else num
    cat = CATEGORICAL_FEATURES if cat is None else cat
    return ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough", num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])


def clean_names(names):
    return [n.replace("num__", "").replace("cat__", "") for n in names]


@st.cache_resource(show_spinner="Brewing the models — first load only, about 30–60 seconds…")
def train_binary():
    df = load_data()
    X, y = df[FEATURES], df["Has_Health_Issue"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    models = {
        "Baseline (majority)": Pipeline([("prep", make_preprocessor()),
                                         ("model", DummyClassifier(strategy="most_frequent"))]),
        "Logistic Regression": Pipeline([("prep", make_preprocessor()),
                                         ("model", LogisticRegression(max_iter=1000))]),
        "Decision Tree": Pipeline([("prep", make_preprocessor(scale=False)),
                                   ("model", DecisionTreeClassifier(random_state=RANDOM_STATE))]),
        "Random Forest": Pipeline([("prep", make_preprocessor(scale=False)),
                                   ("model", RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1))]),
    }

    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    rows = []
    for name, pipe in models.items():
        s = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
        rows.append({"Model": name, **{m: s[f"test_{m}"].mean() for m in scoring},
                     "F1 std": s["test_f1"].std()})
    cv_results = pd.DataFrame(rows).rename(columns={"accuracy": "Accuracy", "precision": "Precision",
                                                    "recall": "Recall", "f1": "F1", "roc_auc": "ROC AUC"})

    tree_grid = GridSearchCV(models["Decision Tree"],
                             {"model__max_depth": [2, 3, 4, 5, 6, 8, None],
                              "model__min_samples_leaf": [1, 5, 20]},
                             cv=cv, scoring="f1", n_jobs=-1).fit(X_train, y_train)
    rf_grid = GridSearchCV(models["Random Forest"],
                           {"model__max_depth": [4, 6, 10, None],
                            "model__min_samples_leaf": [1, 5]},
                           cv=cv, scoring="f1", n_jobs=-1).fit(X_train, y_train)
    dc = pd.DataFrame(tree_grid.cv_results_)
    depth_curve = pd.DataFrame({
        "max_depth": ["None" if pd.isna(d) else str(int(d)) for d in dc["param_model__max_depth"]],
        "min_samples_leaf": dc["param_model__min_samples_leaf"].astype(int).astype(str),
        "CV F1": dc["mean_test_score"].to_numpy()})

    final = {
        "Baseline (majority)": models["Baseline (majority)"].fit(X_train, y_train),
        "Logistic Regression": models["Logistic Regression"].fit(X_train, y_train),
        "Decision Tree (tuned)": tree_grid.best_estimator_,
        "Random Forest (tuned)": rf_grid.best_estimator_,
    }

    rows, cms, roc = [], {}, []
    for name, pipe in final.items():
        pred, proba = pipe.predict(X_test), pipe.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, proba)
        rows.append({"Model": name, "Accuracy": accuracy_score(y_test, pred),
                     "Precision": precision_score(y_test, pred, zero_division=0),
                     "Recall": recall_score(y_test, pred), "F1": f1_score(y_test, pred), "ROC AUC": auc})
        cms[name] = confusion_matrix(y_test, pred)
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc.append(pd.DataFrame({"False positive rate": fpr, "True positive rate": tpr,
                                 "Model": name, "AUC": round(auc, 3)}))
    test_results = pd.DataFrame(rows)

    perm = permutation_importance(final["Random Forest (tuned)"], X_test, y_test, scoring="f1",
                                  n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
    importance = pd.DataFrame({"Feature": X_test.columns, "Importance": perm.importances_mean,
                               "Std": perm.importances_std})

    lr = final["Logistic Regression"]
    coefs = pd.DataFrame({"Feature": clean_names(lr.named_steps["prep"].get_feature_names_out()),
                          "Coefficient": lr.named_steps["model"].coef_[0]})

    small_tree = Pipeline([("prep", make_preprocessor(scale=False)),
                           ("model", DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE))]
                          ).fit(X_train, y_train)
    small_names = clean_names(small_tree.named_steps["prep"].get_feature_names_out())
    small_acc = accuracy_score(y_test, small_tree.predict(X_test))

    best = rf_grid.best_params_

    def cv_f1(feats):
        num = [f for f in NUMERIC_FEATURES if f in feats]
        cat = [f for f in CATEGORICAL_FEATURES if f in feats]
        pipe = Pipeline([("prep", make_preprocessor(scale=False, num=num, cat=cat)),
                         ("model", RandomForestClassifier(
                             n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1,
                             max_depth=best["model__max_depth"],
                             min_samples_leaf=best["model__min_samples_leaf"]))])
        return cross_validate(pipe, X_train[feats], y_train, cv=cv, scoring="f1")["test_score"].mean()

    ablation = pd.DataFrame({"Feature set": ["All features", "Without Coffee_Intake",
                                             "Only Sleep_Hours, Age, BMI", "Only Coffee_Intake"]})
    ablation["CV F1"] = [cv_f1(FEATURES), cv_f1([f for f in FEATURES if f != "Coffee_Intake"]),
                         cv_f1(["Sleep_Hours", "Age", "BMI"]), cv_f1(["Coffee_Intake"])]

    return dict(cv_results=cv_results, tree_params=tree_grid.best_params_, tree_cv=tree_grid.best_score_,
                rf_params=rf_grid.best_params_, rf_cv=rf_grid.best_score_, depth_curve=depth_curve,
                final=final, test_results=test_results, cms=cms, roc=pd.concat(roc),
                importance=importance, coefs=coefs, small_tree=small_tree, small_names=small_names,
                small_acc=small_acc, ablation=ablation, n_test=len(y_test))


@st.cache_resource(show_spinner="Brewing the severity models — first load only…")
def train_severity():
    df = load_data()
    X, y = df[FEATURES], df["Severity"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    models = {
        "Baseline (majority)": Pipeline([("prep", make_preprocessor()),
                                         ("model", DummyClassifier(strategy="most_frequent"))]),
        "Logistic Regression": Pipeline([("prep", make_preprocessor()),
                                         ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
        "Decision Tree": Pipeline([("prep", make_preprocessor(scale=False)),
                                   ("model", DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight="balanced"))]),
        "Random Forest": Pipeline([("prep", make_preprocessor(scale=False)),
                                   ("model", RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE,
                                                                    n_jobs=-1, class_weight="balanced"))]),
    }
    grids = {
        "Decision Tree": {"model__max_depth": [3, 4, 5, 6, 8, None], "model__min_samples_leaf": [1, 5, 20]},
        "Random Forest": {"model__max_depth": [6, 10, None], "model__min_samples_leaf": [1, 5]},
    }
    rows, fitted, params, cms = [], {}, {}, {}
    for name, pipe in models.items():
        if name in grids:
            g = GridSearchCV(pipe, grids[name], cv=cv, scoring="f1_macro", n_jobs=-1).fit(X_train, y_train)
            est, cv_score, params[name] = g.best_estimator_, g.best_score_, g.best_params_
        else:
            cv_score = cross_validate(pipe, X_train, y_train, cv=cv, scoring="f1_macro")["test_score"].mean()
            est = pipe.fit(X_train, y_train)
        fitted[name] = est
        pred = est.predict(X_test)
        cms[name] = confusion_matrix(y_test, pred, labels=SEVERITY_LABELS)
        rows.append({"Model": name, "CV macro-F1": cv_score, "Test accuracy": accuracy_score(y_test, pred),
                     "Test macro-F1": f1_score(y_test, pred, average="macro")})
    results = pd.DataFrame(rows)
    best_name = results[results["Model"] != "Baseline (majority)"].set_index("Model")["CV macro-F1"].idxmax()
    rep = pd.DataFrame(classification_report(y_test, fitted[best_name].predict(X_test),
                                             labels=SEVERITY_LABELS, output_dict=True)).T
    rep = rep.loc[SEVERITY_LABELS].rename(columns={"precision": "Precision", "recall": "Recall",
                                                   "f1-score": "F1", "support": "Test people"})
    rep["Test people"] = rep["Test people"].astype(int)
    return dict(results=results, fitted=fitted, params=params, cms=cms, best_name=best_name,
                report=rep.reset_index(names="Class"))


# =========================================================================== pages
def page_overview():
    df = load_data()
    st.markdown("""
<div class="hero">
  <span class="tag">ML 128-357 · Final project</span>
  <h1>Coffee or Coffin</h1>
  <p>Can we predict who has a health issue from coffee intake and lifestyle — and does coffee actually matter?</p>
</div>""", unsafe_allow_html=True)

    c = st.columns(4)
    c[0].metric("People", f"{len(df):,}")
    c[1].metric("Variables", "15", help="16 columns minus the ID")
    c[2].metric("Have a health issue", f"{df['Has_Health_Issue'].mean():.1%}")
    c[3].metric("Missing values", "0")

    st.write("")
    c1, c2, c3 = st.columns(3)
    with c1:
        card("The question", "<p>Can a model identify people with a health issue from their coffee intake, "
             "sleep, body measurements and lifestyle? Which factors does it actually rely on?</p>")
    with c2:
        card("The approach", "<ul style='padding-left:1.1rem'>"
             "<li><b>Main:</b> binary classification (issue / no issue)</li>"
             "<li><b>Extension:</b> 3-class severity</li>"
             "<li>Baseline, Logistic Regression, Decision Tree, Random Forest</li></ul>")
    with c3:
        card("The answer", "<p>Tree models reach <b>≈98–99% accuracy</b> using only <b>sleep, age and BMI</b>. "
             "Coffee looks related at first, but that link disappears once sleep is taken into account.</p>")

    st.write("")
    st.subheader("How to use this app")
    steps = st.columns(4)
    for col, (title, text) in zip(steps, [
            ("Data & Explore", "What is in the dataset, quality checks and first patterns."),
            ("Model results", "How the four models compare on unseen test data."),
            ("Insights", "What the model relies on, and the coffee finding."),
            ("Try a prediction", "Enter a profile and see the prediction live.")]):
        with col:
            card(title, f"<p>{text}</p>")

    st.write("")
    st.warning("**Synthetic data — not medical advice.** The dataset is computer-generated, so results describe how "
               "the data was generated, not real human health. It has no mortality outcome, so it cannot predict "
               "early death.")


def page_data():
    df = load_data()
    raw = df.drop(columns=["Has_Health_Issue", "Status", "Severity"])
    page_header("Data", "Global Coffee Health Dataset (synthetic_coffee_health.csv), Kaggle · one row per person")
    takeaway("The data is clean: <b>no missing values and no duplicates</b>. Four columns are dropped before "
             "modelling because they repeat information that is already in other columns.")

    t1, t2, t3, t4 = st.tabs(["Preview", "Variables", "Quality checks", "Dropped columns"])
    with t1:
        st.dataframe(raw.head(100), hide_index=True, height=420)
        st.caption("First 100 of 10,000 rows. The text `None` in `Health_Issues` means *no health issue* — it is "
                   "read as a category, not as a missing value.")
    with t2:
        st.dataframe(pd.DataFrame([
            ("Demographics", "Age, Gender, Country, Occupation", "Feature"),
            ("Coffee", "Coffee_Intake (cups/day), Caffeine_mg (mg/day)", "Feature (Caffeine_mg dropped)"),
            ("Sleep & stress", "Sleep_Hours, Sleep_Quality, Stress_Level", "Feature (only Sleep_Hours kept)"),
            ("Body", "BMI, Heart_Rate", "Feature"),
            ("Lifestyle", "Physical_Activity_Hours (per week), Smoking (0/1), Alcohol_Consumption (0/1)", "Feature"),
            ("Target source", "Health_Issues: None / Mild / Moderate / Severe", "Target"),
            ("Identifier", "ID", "Dropped")], columns=["Group", "Variables", "Role"]),
            hide_index=True, use_container_width=True)
        st.markdown("**Summary statistics**")
        st.dataframe(df[NUM_COLS].describe().T.round(2), use_container_width=True)
    with t3:
        c = st.columns(3)
        c[0].metric("Missing values", int(raw.isna().sum().sum()))
        c[1].metric("Duplicate IDs", int(raw["ID"].duplicated().sum()))
        c[2].metric("Duplicate rows (ignoring ID)", int(raw.drop(columns="ID").duplicated().sum()))
        q1, q3 = df[NUM_COLS].quantile(0.25), df[NUM_COLS].quantile(0.75)
        iqr = q3 - q1
        out = ((df[NUM_COLS] < q1 - 1.5 * iqr) | (df[NUM_COLS] > q3 + 1.5 * iqr)).sum()
        st.markdown("**Unusual values (outside 1.5 × IQR)**")
        st.dataframe(pd.DataFrame({"Outside 1.5×IQR": out, "Min": df[NUM_COLS].min(),
                                   "Max": df[NUM_COLS].max()}), use_container_width=True)
        st.info("All unusual values are physically plausible (age 18–80, BMI 15–38, sleep 3–10 h), so they are "
                "**kept**. Removing them would remove exactly the higher-risk people we want to detect.")
    with t4:
        for col, reason in DROPPED.items():
            st.markdown(f"- **`{col}`** — {reason}")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Sleep_Hours range in each Sleep_Quality group**")
            st.dataframe(df.groupby("Sleep_Quality")["Sleep_Hours"].agg(["min", "max", "count"]),
                         use_container_width=True)
        with c2:
            st.markdown("**Stress_Level vs Sleep_Quality** (each stress level matches exactly one sleep group)")
            st.dataframe(pd.crosstab(df["Stress_Level"], df["Sleep_Quality"]), use_container_width=True)
        st.caption(f"Correlation Coffee_Intake vs Caffeine_mg: {df['Coffee_Intake'].corr(df['Caffeine_mg']):.4f}")


def page_explore():
    df = load_data()
    page_header("Explore", "First look at the patterns before any modelling")
    takeaway("People with a health issue <b>sleep less</b>, are <b>older</b> and have a <b>higher BMI</b>. "
             "Health issues also rise with coffee intake — but heavy coffee drinkers sleep less, so this may be "
             "an indirect effect (tested on the <i>Insights</i> page).")

    t1, t2, t3, t4 = st.tabs(["Targets", "Feature distributions", "Correlations", "Groups & coffee"])
    with t1:
        c1, c2, c3 = st.columns(3)
        for col, field, order, scale, title in [
                (c1, "Health_Issues", ["None", "Mild", "Moderate", "Severe"],
                 alt.Scale(domain=["None", "Mild", "Moderate", "Severe"], range=[LATTE, CARAMEL, MOCHA, ESPRESSO]),
                 "Original Health_Issues"),
                (c2, "Status", ["No issue", "Issue"], ISSUE_COLORS, "Main target: has an issue?"),
                (c3, "Severity", SEVERITY_LABELS, SEV_COLORS, "Extension target: severity")]:
            counts = df[field].value_counts().reindex(order).rename_axis(field).reset_index(name="People")
            base = alt.Chart(counts, title=title).encode(
                x=alt.X(f"{field}:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("People:Q", title="People"))
            with col:
                chart((base.mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
                    color=alt.Color(f"{field}:N", scale=scale, legend=None),
                    tooltip=[field, "People"]) + base.mark_text(dy=-8, color=ESPRESSO).encode(text="People:Q")),
                    height=300)
        st.caption("`Severe` has only 17 people (0.17%), too few to learn from, so it is merged with `Moderate` "
                   "for the extension. The binary target is reasonably balanced (≈59% / 41%).")
    with t2:
        feat = st.segmented_control("Feature", list(LABELS.keys()), default="Sleep_Hours",
                                    format_func=lambda f: LABELS[f])
        feat = feat or "Sleep_Hours"
        c1, c2 = st.columns([1, 2])
        with c1:
            chart(alt.Chart(df[[feat, "Status"]]).mark_boxplot(size=60, extent=1.5, median={"color": "#FFF"}).encode(
                x=alt.X("Status:N", sort=["No issue", "Issue"], title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y(f"{feat}:Q", title=LABELS[feat], scale=alt.Scale(zero=False)),
                color=alt.Color("Status:N", scale=ISSUE_COLORS, legend=None)), height=360)
        with c2:
            bins = np.histogram_bin_edges(df[feat], bins=30)
            hist = pd.concat([pd.DataFrame({"x": bins[:-1], "x2": bins[1:],
                                            "People": np.histogram(df.loc[df["Status"] == s, feat], bins)[0],
                                            "Status": s}) for s in ["No issue", "Issue"]])
            chart(alt.Chart(hist).mark_bar(opacity=0.8, stroke="#FBF8F4", strokeWidth=0.5).encode(
                x=alt.X("x:Q", bin="binned", title=LABELS[feat], scale=alt.Scale(zero=False)), x2="x2:Q",
                y=alt.Y("People:Q", stack=None),
                color=alt.Color("Status:N", scale=ISSUE_COLORS, title=None, legend=alt.Legend(orient="top")),
                tooltip=[alt.Tooltip("x:Q", title="From", format=".1f"), alt.Tooltip("x2:Q", title="To", format=".1f"), "Status", "People"]), height=360)
        means = df.groupby("Status")[feat].mean()
        st.caption(f"Average {LABELS[feat].lower()}: **{means['No issue']:.2f}** without an issue vs "
                   f"**{means['Issue']:.2f}** with an issue.")
    with t3:
        corr_cols = NUM_COLS + ["Smoking", "Alcohol_Consumption", "Has_Health_Issue"]
        corr = df[corr_cols].corr().stack().rename_axis(["A", "B"]).reset_index(name="r")
        base = alt.Chart(corr).encode(x=alt.X("A:N", sort=corr_cols, title=None),
                                      y=alt.Y("B:N", sort=corr_cols, title=None))
        chart(base.mark_rect().encode(
            color=alt.Color("r:Q", scale=alt.Scale(scheme="brownbluegreen", domain=[-1, 1], reverse=False),
                            title="r"), tooltip=["A", "B", alt.Tooltip("r:Q", format=".2f")])
              + base.mark_text(fontSize=11).encode(
                  text=alt.Text("r:Q", format=".2f"),
                  color=alt.condition("abs(datum.r) > 0.5", alt.value("#FFF"), alt.value(ESPRESSO))),
              height=520)
        st.caption("`Sleep_Hours` has the strongest link with the target (r ≈ −0.60), then `Age` and `BMI`. "
                   "`Coffee_Intake` and `Caffeine_mg` are almost identical (r ≈ 1.00).")
    with t4:
        c1, c2 = st.columns(2)
        with c1:
            group_col = st.selectbox("Compare health-issue rate by", ["Gender", "Occupation", "Smoking",
                                                                       "Alcohol_Consumption", "Country"])
            rate = df.groupby(group_col)["Has_Health_Issue"].mean().rename("Rate").reset_index()
            rate[group_col] = rate[group_col].astype(str)
            chart(alt.Chart(rate).mark_bar(color=CARAMEL, cornerRadiusEnd=4).encode(
                y=alt.Y(f"{group_col}:N", sort="-x", title=None),
                x=alt.X("Rate:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1]),
                        title="Share with a health issue"),
                tooltip=[group_col, alt.Tooltip("Rate:Q", format=".1%")]), height=max(200, 26 * len(rate)))
        with c2:
            st.markdown("**Health-issue rate by cups of coffee per day**")
            cg = pd.cut(df["Coffee_Intake"], [-0.1, 1, 2, 3, 4, 10], labels=["0-1", "1-2", "2-3", "3-4", "4+"])
            tbl = df.groupby(cg, observed=True)["Has_Health_Issue"].agg(["mean", "count"]).reset_index()
            tbl.columns = ["Cups", "Rate", "People"]
            tbl["Cups"] = tbl["Cups"].astype(str)
            base = alt.Chart(tbl).encode(x=alt.X("Cups:N", title="Cups per day", axis=alt.Axis(labelAngle=0)),
                                         y=alt.Y("Rate:Q", axis=alt.Axis(format="%"), title="Share with an issue",
                                                 scale=alt.Scale(domain=[0, 0.6])))
            chart(base.mark_bar(color=MOCHA, cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
                tooltip=["Cups", alt.Tooltip("Rate:Q", format=".1%"), "People"])
                + base.mark_text(dy=-8, color=ESPRESSO).encode(text=alt.Text("Rate:Q", format=".0%")), height=300)
            st.caption("Looks like more coffee → more health issues. The *Insights* page shows why this is misleading.")


def page_models():
    res = train_binary()
    tr = res["test_results"]
    best = tr.set_index("Model").loc["Random Forest (tuned)"]
    page_header("Model results", "Binary question: does the person have a health issue?")
    takeaway("Tree models reach <b>≈98–99% accuracy</b> on unseen data, far above the 59% baseline. "
             "Logistic Regression is clearly weaker because the pattern is made of <b>sharp thresholds</b> "
             "(e.g. “sleep under 6 hours”), which a single straight boundary cannot capture.")

    c = st.columns(4)
    c[0].metric("Best accuracy (Random Forest)", f"{best['Accuracy']:.1%}",
                f"+{best['Accuracy'] - tr.set_index('Model').loc['Baseline (majority)', 'Accuracy']:.1%} vs baseline")
    c[1].metric("F1 score", f"{best['F1']:.3f}")
    c[2].metric("ROC AUC", f"{best['ROC AUC']:.3f}")
    c[3].metric("Test set (unseen)", f"{res['n_test']:,} people", help="Never used during training or tuning")

    t1, t2, t3, t4, t5 = st.tabs(["Comparison", "Method", "Cross-validation & tuning",
                                  "Confusion matrices", "ROC curves"])
    with t1:
        long = tr.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1"],
                       var_name="Metric", value_name="Score")
        chart(alt.Chart(long).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("Metric:N", title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("Model:N", sort=MODEL_COLORS.domain),
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Model:N", scale=MODEL_COLORS, legend=alt.Legend(orient="top", title=None)),
            tooltip=["Model", "Metric", alt.Tooltip("Score:Q", format=".3f")]), height=340)
        st.dataframe(tr, hide_index=True, use_container_width=True,
                     column_config=metric_cols(["Accuracy", "Precision", "Recall", "F1", "ROC AUC"]))
        st.caption("Test set results. The baseline's precision is 0 because it never predicts “Issue”.")
    with t2:
        c1, c2 = st.columns(2)
        with c1:
            card("Preventing data leakage", "<ol style='padding-left:1.1rem'>"
                 "<li>Drop redundant/derived columns.</li>"
                 "<li>Split <b>80% train / 20% test</b> first, stratified by the target.</li>"
                 "<li>Scaling and one-hot encoding live <b>inside a Pipeline</b>, fitted on training data only.</li>"
                 "<li>The test set is used <b>once</b>, at the very end.</li></ol>")
        with c2:
            card("Why these models", "<ul style='padding-left:1.1rem'>"
                 "<li><b>Baseline</b> — accuracy without learning; a useful model must beat it.</li>"
                 "<li><b>Logistic Regression</b> — simple, interpretable linear model.</li>"
                 "<li><b>Decision Tree</b> — readable if-then rules; handles thresholds naturally.</li>"
                 "<li><b>Random Forest</b> — many trees averaged; more stable; gives importance.</li></ul>")
    with t3:
        cvr = res["cv_results"]
        st.markdown("**5-fold cross-validation on the training set**")
        st.dataframe(cvr, hide_index=True, use_container_width=True,
                     column_config={**metric_cols(["Accuracy", "Precision", "Recall", "F1", "ROC AUC"]),
                                    "F1 std": st.column_config.NumberColumn(format="%.3f")})
        st.caption("Small F1 standard deviation across folds → stable results. CV scores match the test scores "
                   "→ no sign of overfitting.")
        c1, c2 = st.columns([3, 2])
        with c1:
            dc = res["depth_curve"]
            order = ["2", "3", "4", "5", "6", "8", "None"]
            chart(alt.Chart(dc, title="Decision Tree: depth vs CV F1").mark_line(point=True).encode(
                x=alt.X("max_depth:N", sort=order, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("CV F1:Q", scale=alt.Scale(zero=False)),
                color=alt.Color("min_samples_leaf:N", scale=alt.Scale(range=[MOCHA, CARAMEL, LATTE]),
                                legend=alt.Legend(orient="bottom")),
                tooltip=["max_depth", "min_samples_leaf", alt.Tooltip("CV F1:Q", format=".3f")]), height=300)
        with c2:
            st.markdown("**Best settings (GridSearchCV, optimising F1)**")
            st.dataframe(pd.DataFrame([
                ("Decision Tree", str(res["tree_params"]["model__max_depth"]),
                 res["tree_params"]["model__min_samples_leaf"], res["tree_cv"]),
                ("Random Forest", str(res["rf_params"]["model__max_depth"]),
                 res["rf_params"]["model__min_samples_leaf"], res["rf_cv"])],
                columns=["Model", "max_depth", "min_samples_leaf", "CV F1"]),
                hide_index=True, use_container_width=True,
                column_config={"CV F1": st.column_config.NumberColumn(format="%.3f")})
            st.caption("Depth 2–3 is too simple (underfits); beyond ~4 the score levels off.")
    with t4:
        cols = st.columns(3)
        for col, name in zip(cols, ["Logistic Regression", "Decision Tree (tuned)", "Random Forest (tuned)"]):
            with col:
                chart(confusion_chart(res["cms"][name], ["No issue", "Issue"], name))
        st.caption("Rows = actual class, columns = predicted class. Off-diagonal cells are mistakes. "
                   "Logistic Regression misses many real cases (bottom-left).")
    with t5:
        roc = res["roc"]
        roc["Legend"] = roc["Model"] + " (AUC " + roc["AUC"].map("{:.3f}".format) + ")"
        legend_order = [n + f" (AUC {roc.loc[roc['Model'] == n, 'AUC'].iloc[0]:.3f})" for n in MODEL_COLORS.domain]
        chart(alt.Chart(roc).mark_line(strokeWidth=2.5, interpolate="step-after").encode(
            x=alt.X("False positive rate:Q"), y=alt.Y("True positive rate:Q"),
            color=alt.Color("Legend:N", sort=legend_order,
                            scale=alt.Scale(domain=legend_order, range=MODEL_COLORS.range),
                            legend=alt.Legend(orient="bottom-right", title=None))), height=430)
        st.caption("A curve hugging the top-left corner means the model ranks people with an issue above people "
                   "without one almost perfectly (AUC ≈ 1). The baseline is the diagonal (AUC 0.5).")


def page_insights():
    df = load_data()
    res = train_binary()
    page_header("Insights", "What does the model rely on — and does coffee matter?")
    takeaway("Only <b>three variables</b> matter: <b>sleep hours, age and BMI</b>. Coffee seems related at first, "
             "but once sleep is held constant its effect disappears — a clear case of <b>correlation ≠ causation</b>.")

    t1, t2, t3 = st.tabs(["Feature importance", "Decision rules", "The coffee question"])
    with t1:
        c1, c2 = st.columns(2)
        with c1:
            imp = res["importance"]
            base = alt.Chart(imp, title="Permutation importance (Random Forest, test set)").encode(
                y=alt.Y("Feature:N", sort="-x", title=None))
            chart(base.mark_bar(color=MOCHA, cornerRadiusEnd=4).encode(
                x=alt.X("Importance:Q", title="Drop in F1 when the feature is shuffled"),
                tooltip=["Feature", alt.Tooltip("Importance:Q", format=".4f"), alt.Tooltip("Std:Q", format=".4f")]),
                height=360)
        with c2:
            co = res["coefs"].copy()
            co = co.reindex(co["Coefficient"].abs().sort_values(ascending=False).index).head(10)
            co["Direction"] = np.where(co["Coefficient"] > 0, "Raises risk", "Lowers risk")
            chart(alt.Chart(co, title="Logistic Regression: largest coefficients").mark_bar(cornerRadiusEnd=4).encode(
                y=alt.Y("Feature:N", sort="-x", title=None), x=alt.X("Coefficient:Q"),
                color=alt.Color("Direction:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk"],
                                                               range=[MOCHA, LATTE]),
                                legend=alt.Legend(orient="bottom", title=None)),
                tooltip=["Feature", alt.Tooltip("Coefficient:Q", format=".3f")]), height=360)
        st.caption("Permutation importance: shuffle one column and see how much the score drops. Only sleep, "
                   "age and BMI cause any drop; everything else is ≈ 0. Logistic Regression coefficients use "
                   "standardised features, so their sizes are comparable.")
    with t2:
        c1, c2 = st.columns([2, 3])
        with c1:
            st.markdown(f"**A tree with only 3 levels already reaches {res['small_acc']:.1%} test accuracy.** "
                        "Its rules, in plain words:")
            for i, (cond, out) in enumerate([("Sleep under 6 hours", "Issue"),
                                             ("Otherwise, age over 50", "Issue"),
                                             ("Otherwise, BMI over 30 (obese range)", "Issue"),
                                             ("Otherwise", "No issue")], 1):
                st.markdown(f"<div class='rule {'on' if out == 'Issue' else 'off'}'><span class='dot'>{i}</span>"
                            f"<span>{cond} → <b>{out}</b></span></div>", unsafe_allow_html=True)
            st.caption("Such clean thresholds suggest the synthetic data was generated with rules like these.")
        with c2:
            st.graphviz_chart(tree_dot(res["small_tree"].named_steps["model"], res["small_names"]),
                              use_container_width=True)
        with st.expander("Show the tree as text"):
            st.code(export_text(res["small_tree"].named_steps["model"], feature_names=res["small_names"]))
    with t3:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Step 1 — Does the model need coffee?** (Random Forest, 5-fold CV F1)")
            ab = res["ablation"]
            base = alt.Chart(ab).encode(y=alt.Y("Feature set:N", sort=None, title=None))
            chart(base.mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X("CV F1:Q", scale=alt.Scale(domain=[0, 1])),
                color=alt.condition(alt.datum["Feature set"] == "Only Coffee_Intake",
                                    alt.value(LATTE), alt.value(MOCHA)),
                tooltip=["Feature set", alt.Tooltip("CV F1:Q", format=".3f")])
                + base.mark_text(align="left", dx=4, color=ESPRESSO).encode(
                    x="CV F1:Q", text=alt.Text("CV F1:Q", format=".3f")), height=220)
            st.caption("Removing coffee changes nothing; coffee alone is almost useless.")
        with c2:
            st.markdown(f"**Step 2 — Hold sleep constant** (coffee vs sleep correlation: "
                        f"{df['Coffee_Intake'].corr(df['Sleep_Hours']):.2f})")
            tmp = df.assign(
                Sleep=pd.cut(df["Sleep_Hours"], [0, 5.95, 7, 8, 11], labels=["<6 h", "6-7 h", "7-8 h", ">8 h"]),
                Cups=pd.cut(df["Coffee_Intake"], [-0.1, 1, 2, 3, 4, 10], labels=["0-1", "1-2", "2-3", "3-4", "4+"]))
            pv = tmp.groupby(["Sleep", "Cups"], observed=True)["Has_Health_Issue"].mean().rename("Rate").reset_index()
            pv[["Sleep", "Cups"]] = pv[["Sleep", "Cups"]].astype(str)
            base = alt.Chart(pv).encode(x=alt.X("Cups:N", title="Cups of coffee per day", axis=alt.Axis(labelAngle=0)),
                                        y=alt.Y("Sleep:N", sort=["<6 h", "6-7 h", "7-8 h", ">8 h"], title="Sleep"))
            chart(base.mark_rect(cornerRadius=4).encode(
                color=alt.Color("Rate:Q", scale=alt.Scale(range=[CREAM, MOCHA], domain=[0, 1]), legend=None),
                tooltip=["Sleep", "Cups", alt.Tooltip("Rate:Q", format=".0%")])
                + base.mark_text(fontSize=13).encode(
                    text=alt.Text("Rate:Q", format=".0%"),
                    color=alt.condition(alt.datum.Rate > 0.5, alt.value("#FFF"), alt.value(ESPRESSO))), height=220)
            st.caption("Read across a row: within the same sleep group, the rate is about the same for every "
                       "coffee level.")
        st.success("**Conclusion:** the raw coffee link exists because **heavy coffee drinkers sleep less**, and "
                   "sleep is what the label depends on. Coffee is a *confounded* variable: it looks important on "
                   "its own, but adds nothing once sleep is known.")


def page_severity():
    df = load_data()
    sev = train_severity()
    r = sev["results"].set_index("Model")
    best = sev["best_name"]
    page_header("Severity (extension)", "Three classes: None / Mild / Moderate+Severe")
    takeaway("Tree models also separate the three severity levels well (macro-F1 ≈ 0.97). "
             "<b>Moderate+Severe</b> is the hardest class: it is small (≈5%), so some cases are labelled "
             "<i>Mild</i>. Severity rises with <b>age</b> and <b>BMI</b>.")
    c = st.columns(4)
    c[0].metric(f"Test macro-F1 · {best}", f"{r.loc[best, 'Test macro-F1']:.3f}")
    c[1].metric("Test accuracy", f"{r.loc[best, 'Test accuracy']:.1%}")
    c[2].metric("Baseline macro-F1", f"{r.loc['Baseline (majority)', 'Test macro-F1']:.3f}")
    c[3].metric("Moderate+Severe share", f"{(df['Severity'] == 'Moderate+Severe').mean():.1%}")

    t1, t2, t3 = st.tabs(["Comparison", "Best model detail", "Class profiles"])
    with t1:
        st.dataframe(sev["results"], hide_index=True, use_container_width=True,
                     column_config=metric_cols(["CV macro-F1", "Test accuracy", "Test macro-F1"]))
        st.markdown("Because the classes are imbalanced we use a **stratified** split, "
                    "`class_weight=\"balanced\"`, and **macro-F1** (every class counts equally). The best model is "
                    "chosen by **CV score**, not by test score.")
        st.caption(f"Tuned settings: {sev['params']}")
    with t2:
        c1, c2 = st.columns([1, 1])
        with c1:
            st.dataframe(sev["report"], hide_index=True, use_container_width=True,
                         column_config={m: st.column_config.NumberColumn(format="%.3f")
                                        for m in ["Precision", "Recall", "F1"]})
            st.caption("Recall for Moderate+Severe is the lowest: a few of these cases are predicted as Mild "
                       "(see the bottom row of the matrix).")
        with c2:
            chart(confusion_chart(sev["cms"][best], SEVERITY_LABELS, f"{best} — test set"))
    with t3:
        prof = df.groupby("Severity")[["Age", "BMI", "Sleep_Hours", "Coffee_Intake",
                                       "Physical_Activity_Hours"]].mean().loc[SEVERITY_LABELS].reset_index()
        long = prof.melt(id_vars="Severity", var_name="Feature", value_name="Mean")
        long["Feature"] = long["Feature"].map(LABELS)
        chart(alt.Chart(long).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("Severity:N", sort=SEVERITY_LABELS, title=None, axis=alt.Axis(labels=False, ticks=False)),
            y=alt.Y("Mean:Q", title=None),
            color=alt.Color("Severity:N", scale=SEV_COLORS, legend=alt.Legend(orient="top", title=None)),
            column=alt.Column("Feature:N", title=None, header=alt.Header(labelFontSize=12),
                              sort=[LABELS[f] for f in ["Age", "BMI", "Sleep_Hours", "Coffee_Intake",
                                                        "Physical_Activity_Hours"]]),
            tooltip=["Severity", "Feature", alt.Tooltip("Mean:Q", format=".2f")]
        ).properties(width=150, height=250).resolve_scale(y="independent"))
        st.caption("Average values per class. Age and BMI rise with severity; sleep drops; coffee and "
                   "activity barely change.")


def page_predict():
    df = load_data()
    res = train_binary()
    sev = train_severity()
    page_header("Try a prediction", "Enter a profile and see what the trained models predict")

    left, right = st.columns([5, 4], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("**Body & sleep**")
            c1, c2 = st.columns(2)
            age = c1.slider("Age", 18, 80, 30)
            sleep = c2.slider("Sleep (hours/night)", 3.0, 10.0, 7.0, 0.1)
            bmi = c1.slider("BMI", 15.0, 38.0, 24.0, 0.1)
            heart = c2.slider("Resting heart rate (bpm)", 50, 110, 70)
            st.markdown("**Lifestyle**")
            c1, c2 = st.columns(2)
            coffee = c1.slider("Coffee (cups/day)", 0.0, 8.0, 2.5, 0.1)
            activity = c2.slider("Activity (hours/week)", 0.0, 15.0, 7.5, 0.5)
            smoking = c1.toggle("Smoker")
            alcohol = c2.toggle("Drinks alcohol")
            with st.expander("Demographics & model"):
                c1, c2 = st.columns(2)
                gender = c1.selectbox("Gender", sorted(df["Gender"].unique()))
                occupation = c2.selectbox("Occupation", sorted(df["Occupation"].unique()))
                country = c1.selectbox("Country", sorted(df["Country"].unique()))
                model_name = c2.selectbox("Binary model", ["Random Forest (tuned)", "Decision Tree (tuned)",
                                                           "Logistic Regression"])

    person = pd.DataFrame([{
        "Age": age, "Coffee_Intake": coffee, "Sleep_Hours": sleep, "BMI": bmi, "Heart_Rate": heart,
        "Physical_Activity_Hours": activity, "Smoking": int(smoking), "Alcohol_Consumption": int(alcohol),
        "Gender": gender, "Country": country, "Occupation": occupation}])[FEATURES]
    p_issue = res["final"][model_name].predict_proba(person)[0, 1]
    sev_model = sev["fitted"][sev["best_name"]]
    sev_pred = sev_model.predict(person)[0]
    sev_proba = pd.Series(sev_model.predict_proba(person)[0], index=sev_model.classes_).reindex(SEVERITY_LABELS)

    with right:
        issue = p_issue >= 0.5
        bg = f"linear-gradient(135deg, {ESPRESSO}, {MOCHA})" if issue else f"linear-gradient(135deg, {CARAMEL}, #C9A27C)"
        st.markdown(f"""
<div class="verdict" style="background:{bg}">
  <div class="small">Prediction · {model_name}</div>
  <div class="big">{'Health issue likely' if issue else 'No health issue'}</div>
  <div class="small">Probability of a health issue: <b>{p_issue:.0%}</b> · predicted severity: <b>{sev_pred}</b></div>
</div>""", unsafe_allow_html=True)
        st.write("")
        st.markdown(f"**Severity probabilities** ({sev['best_name']})")
        colors = dict(zip(SEVERITY_LABELS, [LATTE, CARAMEL, MOCHA]))
        bars = "".join(
            f"<div style='display:flex;align-items:center;gap:.6rem;margin:.35rem 0'>"
            f"<span style='width:8.5rem;font-size:.9rem'>{lab}</span>"
            f"<div style='flex:1;background:#EEE6DC;border-radius:6px;height:1.3rem'>"
            f"<div style='width:{max(p, 0.005) * 100:.1f}%;background:{colors[lab]};height:100%;border-radius:6px'></div></div>"
            f"<span style='width:3rem;text-align:right;font-weight:600'>{p:.0%}</span></div>"
            for lab, p in sev_proba.fillna(0).items())
        st.markdown(bars, unsafe_allow_html=True)
        st.write("")
        st.markdown("**Which rules does this profile trigger?**")
        for on, text in [(sleep < 6, f"Sleep under 6 hours (yours: {sleep:.1f} h)"),
                         (age > 50, f"Age over 50 (yours: {age})"),
                         (bmi > 30, f"BMI over 30 (yours: {bmi:.1f})")]:
            st.markdown(f"<div class='rule {'on' if on else 'off'}'><span class='dot'>{'✓' if on else '–'}</span>"
                        f"<span>{text}</span></div>", unsafe_allow_html=True)

    st.info("**Try this:** move only the coffee slider — the prediction barely changes. Then lower sleep below "
            "6 hours. This is the project's main finding in action. *Educational demo on synthetic data — "
            "not medical advice.*")


def page_conclusion():
    page_header("Conclusion", "Findings, limitations and responsible use")
    takeaway("<b>High accuracy does not automatically mean real-world insight.</b> The model has essentially "
             "re-discovered the rules used to generate this synthetic data — understanding <i>why</i> a model "
             "works matters as much as its score.", label="Main lesson")

    t1, t2, t3 = st.tabs(["Findings", "Limitations", "Ethics & responsible use"])
    with t1:
        c1, c2 = st.columns(2)
        with c1:
            card("What we found", "<ul style='padding-left:1.1rem'>"
                 "<li>Tree models: ≈98–99% test accuracy vs 59% baseline and ≈84% Logistic Regression.</li>"
                 "<li>Only <b>sleep hours, age and BMI</b> matter.</li>"
                 "<li>Three simple rules explain almost every prediction.</li>"
                 "<li>Severity is also predictable (macro-F1 ≈ 0.97); the small Moderate+Severe class is hardest.</li></ul>")
        with c2:
            card("Was it surprising?", "<p>Yes — real health data is never this clean. Together with the very simple "
                 "rules, the near-perfect score strongly suggests <code>Health_Issues</code> was generated with "
                 "<b>fixed rules</b> on sleep, age and BMI. Coffee, smoking, alcohol and activity — which we "
                 "expected to matter — have no effect at all.</p>")
    with t2:
        for title, text in [
                ("Synthetic data", "Patterns reflect how the data was generated; results cannot be generalised to real people."),
                ("No mortality outcome", "The data cannot say anything about early death."),
                ("Correlation, not causation", "Even with real data, the model only shows associations."),
                ("Vague target", "`Health_Issues` does not say *which* issue; Mild/Moderate have no clinical definition."),
                ("Tiny Severe class", "Only 17 people, so it had to be merged with Moderate."),
                ("Self-reported style variables", "In reality coffee, sleep and activity would be noisy self-reports."),
                ("Redundant variables", "`Sleep_Quality`, `Stress_Level` and `Caffeine_mg` duplicate other columns.")]:
            st.markdown(f"- **{title}** — {text}")
    with t3:
        c1, c2 = st.columns(2)
        with c1:
            card("Privacy", "<p>Synthetic data contains no real people. Real health data would need consent "
                 "and anonymisation.</p>")
            st.write("")
            card("Fairness", "<p>The model relies heavily on <b>age</b>. Using age or BMI to flag people "
                 "(e.g. insurance or hiring) could be discriminatory.</p>")
        with c2:
            card("Over-trust", "<p>A high score could make people trust the model too much. It must not be used "
                 "as medical advice.</p>")
            st.write("")
            card("Errors matter differently", "<p>Missing someone with a health issue (false negative) is usually "
                 "worse than a false alarm, so a real system would prioritise <b>recall</b>.</p>")


# =========================================================================== navigation
def main():
    if not DATA_PATH.exists():
        st.error(f"Dataset not found at `{DATA_PATH}`. Put `synthetic_coffee_health.csv` in the `dataset/` folder.")
        st.stop()

    nav = st.navigation({
        "Project": [st.Page(page_overview, title="Overview", default=True)],
        "Analysis": [st.Page(page_data, title="Data", url_path="data"),
                     st.Page(page_explore, title="Explore", url_path="explore")],
        "Modelling": [st.Page(page_models, title="Model results", url_path="models"),
                      st.Page(page_insights, title="Insights", url_path="insights"),
                      st.Page(page_severity, title="Severity", url_path="severity")],
        "Demo": [st.Page(page_predict, title="Try a prediction", url_path="predict")],
        "Wrap-up": [st.Page(page_conclusion, title="Conclusion", url_path="conclusion")],
    })
    with st.sidebar:
        st.caption("ML 128-357 · Final project  \nSynthetic data · not medical advice")
    nav.run()


main()

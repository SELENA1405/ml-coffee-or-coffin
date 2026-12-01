"""
Coffee or Coffin — Streamlit dashboard for the ML final project (128-357).

Main question : can we predict whether a person has a health issue (binary)?
Evaluation    : which decision threshold, and can the predicted probabilities be trusted?
Extension A   : can we predict how severe it is (None / Mild / Moderate+Severe)?
Extension B   : can coffee intake predict sleep hours (regression)?

Run from the repository root:
    streamlit run app.py
"""
import warnings
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, classification_report,
                             confusion_matrix, f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, KFold, StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)
from sklearn.neighbors import KNeighborsRegressor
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
PROBA_MODELS = ["Logistic Regression", "Decision Tree (tuned)", "Random Forest (tuned)"]
RECALL_TARGET = 0.99                                       # "catch at least 99% of people with an issue"
THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
SLEEP_NUM_FEATURES = [f for f in NUMERIC_FEATURES if f != "Sleep_Hours"]
REG_MODELS = ["Baseline (mean)", "Linear Regression (coffee only)", "KNN Regression (coffee only)",
              "Linear Regression (all features)"]
DROPPED = {"ID": "Row number only, carries no information.",
           "Caffeine_mg": "≈ Coffee_Intake × 95 (r = 0.9998), so it duplicates Coffee_Intake.",
           "Sleep_Quality": "Just Sleep_Hours cut into bins.",
           "Stress_Level": "Maps one-to-one onto Sleep_Quality, so it is also derived from Sleep_Hours."}
LABELS = {"Age": "Age (years)", "Coffee_Intake": "Coffee (cups/day)", "Caffeine_mg": "Caffeine (mg/day)",
          "Sleep_Hours": "Sleep (hours/night)", "BMI": "BMI", "Heart_Rate": "Heart rate (bpm)",
          "Physical_Activity_Hours": "Activity (hours/week)"}

# Palette: Cowhide Cocoa, Spiced Wine, Toasted Caramel, Olive Harvest, Golden Batter (+ light tints of them)
COCOA, WINE, CARAMEL, OLIVE, BATTER = "#442D1C", "#743014", "#84592B", "#9D9167", "#E8D1A7"
ESPRESSO, MOCHA, LATTE, CREAM = COCOA, WINE, OLIVE, "#F4E8CF"   # roles used throughout the app
ISSUE_COLORS = alt.Scale(domain=["No issue", "Issue"], range=[LATTE, MOCHA])
SEV_COLORS = alt.Scale(domain=SEVERITY_LABELS, range=[LATTE, CARAMEL, ESPRESSO])
MODEL_COLORS = alt.Scale(
    domain=["Baseline (majority)", "Logistic Regression", "Decision Tree (tuned)", "Random Forest (tuned)"],
    range=["#C4BA9A", LATTE, CARAMEL, MOCHA])
PROBA_COLORS = alt.Scale(domain=PROBA_MODELS, range=[LATTE, CARAMEL, MOCHA])

st.set_page_config(page_title="Coffee or Coffin", page_icon=str(Path(__file__).parent / "assets" / "icon.svg"),
                   layout="wide")

st.markdown(f"""
<style>
/* Page background: warm near-white, with very soft Olive and Golden Batter glows and a faint dot texture */
.stApp, [data-testid="stAppViewContainer"] {{
    background-color: #FCFAF5;
    background-image:
        radial-gradient(ellipse 1000px 650px at 100% 0%, rgba(157,145,103,.10), transparent 70%),
        radial-gradient(ellipse 900px 700px at 0% 100%, rgba(232,209,167,.22), transparent 70%),
        radial-gradient(rgba(68,45,28,.045) 1px, transparent 1.3px);
    background-size: auto, auto, 22px 22px;
    background-attachment: fixed;
}}
[data-testid="stMain"], [data-testid="stHeader"] {{background: transparent;}}
/* Sidebar: light Olive Harvest tint */
section[data-testid="stSidebar"] > div:first-child, section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #F1F0E6 0%, #E8E6D6 100%);
}}
.block-container {{padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1250px;}}
.callout {{border-radius: 12px; padding: .9rem 1.1rem .9rem 1.2rem; margin: .6rem 0 1rem; line-height: 1.55;
          border: 1px solid #E3D2AE; border-left: 5px solid {OLIVE}; background: #FFFCF6; color: #4A3322;}}
.callout.warn {{background: #F6E3D6; border-color: #D9AE96; border-left-color: {MOCHA};}}
.callout.good {{background: linear-gradient(135deg, {ESPRESSO}, {MOCHA}); border: 0; color: #FBF3E3;}}
.callout.good b {{color: #FFFCF6;}}
section[data-testid="stSidebar"] .stCaption p {{color: #75604A;}}
[data-testid="stMarkdownContainer"] code, .card code {{color: {MOCHA} !important; background: #F4E8CF !important;
    border-radius: 5px; padding: .05rem .35rem; font-size: .85em;}}
.eyebrow {{display: inline-block; font-size: .72rem; font-weight: 600; letter-spacing: .09em; text-transform: uppercase;
           color: {MOCHA}; background: #F4E8CF; border: 1px solid #E3D2AE; border-radius: 999px;
           padding: .22rem .75rem; margin-bottom: .55rem;}}
.grid {{display: grid; gap: 1rem; margin: .2rem 0 1.1rem;}}
.grid .card {{height: 100%; box-sizing: border-box;}}
@media (max-width: 900px) {{ .grid {{grid-template-columns: 1fr !important;}} }}
.card .num {{display: inline-flex; align-items: center; justify-content: center; width: 1.6rem; height: 1.6rem;
             border-radius: 50%; background: {MOCHA}; color: #FBF3E3; font-size: .8rem; font-weight: 700;
             margin-bottom: .55rem;}}
.card .where {{display: block; margin-top: .6rem; font-size: .8rem; color: {CARAMEL}; font-weight: 600;}}
.hero .pills {{margin-top: 1.1rem; display: flex; flex-wrap: wrap; gap: .45rem;}}
.hero .pill {{background: rgba(255,248,240,.12); border: 1px solid rgba(255,248,240,.25); border-radius: 999px;
              padding: .25rem .8rem; font-size: .82rem; color: #FBF3E3;}}
h1, h2, h3 {{color: {ESPRESSO}; letter-spacing: -0.01em;}}
.hero {{background: linear-gradient(135deg, {ESPRESSO} 0%, {MOCHA} 55%, {CARAMEL} 100%);
        color: #FBF3E3; padding: 2.2rem 2.4rem; border-radius: 18px; margin-bottom: 1.4rem;}}
.hero h1 {{color: #FBF3E3; margin: 0; font-size: 2.6rem;}}
.hero p {{color: #F1E2C4; font-size: 1.1rem; margin: .5rem 0 0;}}
.hero .tag {{display: inline-block; background: rgba(255,255,255,.15); border-radius: 999px;
             padding: .2rem .8rem; font-size: .8rem; margin-bottom: .8rem;}}
.page-title {{margin-bottom: .2rem;}}
.page-sub {{color: #75604A; font-size: 1.02rem; margin-bottom: 1rem;}}
.takeaway {{background: linear-gradient(135deg, #F4F3EA 0%, #EEECDF 100%); border: 1px solid #DEDBC6;
            border-radius: 14px; padding: 1rem 1.25rem 1.05rem; margin: .3rem 0 1.2rem; line-height: 1.6;
            color: {ESPRESSO}; box-shadow: 0 1px 3px rgba(68,45,28,.04);}}
.takeaway b.k {{display: block; width: fit-content; background: #E2DFCB; color: #5E5838; font-size: .7rem;
               font-weight: 700; letter-spacing: .09em; text-transform: uppercase; padding: .18rem .65rem;
               border-radius: 999px; margin-bottom: .5rem;}}
.card {{background: #FFFCF6; border: 1px solid #E3D2AE; border-radius: 14px; padding: 1.1rem 1.25rem;
        height: 100%; box-shadow: 0 1px 3px rgba(60,36,22,.05);}}
.card h4 {{margin: 0 0 .4rem; color: {MOCHA}; font-size: 1rem;}}
.card p, .card li {{margin: 0; color: #4A3322; font-size: .95rem; line-height: 1.5;}}
.rule {{display: flex; align-items: center; gap: .7rem; padding: .65rem .9rem; border-radius: 10px;
        margin-bottom: .5rem; border: 1px solid #E3D2AE; background: #FFFCF6;}}
.rule.on {{border-color: {MOCHA}; background: #F4E8CF;}}
.rule .dot {{width: 1.5rem; height: 1.5rem; border-radius: 50%; display: flex; align-items: center; box-sizing: border-box;
             justify-content: center; font-weight: 700; font-size: .85rem; flex-shrink: 0;}}
.rule.on .dot {{background: {MOCHA}; color: #FBF3E3;}}
.rule.off .dot {{background: #EFE3C8; color: #8C7A62; border: 2px solid #D9C69C;}}
.verdict {{border-radius: 14px; padding: 1.3rem 1.4rem; color: #FBF3E3;}}
.verdict .big {{font-size: 2rem; font-weight: 700; margin: .1rem 0;}}
.verdict .small {{opacity: .85; font-size: .9rem;}}
div[data-testid="stMetric"] {{background: #FFFCF6; border: 1px solid #E3D2AE; border-radius: 14px;
                              padding: 14px 18px; box-shadow: 0 1px 3px rgba(60,36,22,.05);}}
div[data-testid="stMetricLabel"] p {{color: #75604A;}}
button[data-baseweb="tab"] p {{font-size: 1rem;}}
</style>
""", unsafe_allow_html=True)


# =========================================================================== small UI helpers
def page_header(title: str, subtitle: str, eyebrow: str = ""):
    """Page title. The eyebrow links the page to the matching section of the presentation outline."""
    tag = f"<span class='eyebrow'>{eyebrow}</span>" if eyebrow else ""
    st.markdown(f"{tag}<h1 class='page-title'>{title}</h1><div class='page-sub'>{subtitle}</div>",
                unsafe_allow_html=True)


def takeaway(html: str, label: str = "Key takeaway"):
    st.markdown(f"<div class='takeaway'><b class='k'>{label}</b>{html}</div>", unsafe_allow_html=True)


def callout(html: str, kind: str = "note"):
    """Themed replacement for st.info / st.warning / st.success (kind: note, warn, good)."""
    st.markdown(f"<div class='callout {kind}'>{html}</div>", unsafe_allow_html=True)


def card(title: str, body_html: str):
    st.markdown(f"<div class='card'><h4>{title}</h4>{body_html}</div>", unsafe_allow_html=True)


def card_grid(items, cols: int = 3):
    """Cards of equal height in a CSS grid. items: (title, body_html) or (title, body_html, number, where)."""
    html = []
    for it in items:
        title, body = it[0], it[1]
        num = f"<span class='num'>{it[2]}</span>" if len(it) > 2 and it[2] else ""
        where = f"<span class='where'>{it[3]}</span>" if len(it) > 3 and it[3] else ""
        html.append(f"<div class='card'>{num}<h4>{title}</h4>{body}{where}</div>")
    st.markdown(f"<div class='grid' style='grid-template-columns: repeat({cols}, minmax(0, 1fr))'>"
                f"{''.join(html)}</div>", unsafe_allow_html=True)


def at_threshold(y, p, t: float):
    """Metrics and confusion matrix when people with score >= t are flagged as 'Issue'."""
    pred = (p >= t).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    return {"Threshold": t, "Accuracy": accuracy_score(y, pred),
            "Precision": precision_score(y, pred, zero_division=0), "Recall": recall_score(y, pred),
            "F1": f1_score(y, pred, zero_division=0),
            "Missed cases (FN)": int(cm[1, 0]), "False alarms (FP)": int(cm[0, 1])}, cm


def chart(c, height=None):
    c = c.configure(background="transparent").configure_view(strokeWidth=0).configure_axis(
        labelColor="#5A4130", titleColor="#5A4130", gridColor="#EFE3C8", domainColor="#CDB894",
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
        color=alt.condition(alt.datum.Count > float(cm.max()) / 2, alt.value("#FBF3E3"), alt.value(ESPRESSO)))
    return (rect + text).properties(title=title, height=95 * len(labels))


def tree_dot(model, names) -> str:
    """Graphviz description of a fitted decision tree, in the app's colours."""
    t = model.tree_
    lines = ['digraph T {', 'graph [bgcolor="transparent", ranksep=0.35, nodesep=0.3];',
             'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, penwidth=0];',
             'edge [color="#84592B", fontname="Helvetica", fontsize=10, fontcolor="#743014"];']
    for i in range(t.node_count):
        counts = t.value[i][0] * t.weighted_n_node_samples[i]
        n = int(t.n_node_samples[i])
        if t.children_left[i] == -1:  # leaf
            issue = counts[1] > counts[0]
            share = counts[1] / counts.sum()
            lines.append(f'n{i} [label="{"Issue" if issue else "No issue"}\\n{n:,} people · {share:.0%} with issue", '
                         f'fillcolor="{MOCHA if issue else LATTE}", fontcolor="{"#FBF3E3" if issue else ESPRESSO}"];')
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

    rows, cms, roc, proba_test = [], {}, [], {}
    for name, pipe in final.items():
        pred, proba = pipe.predict(X_test), pipe.predict_proba(X_test)[:, 1]
        proba_test[name] = proba
        auc = roc_auc_score(y_test, proba)
        rows.append({"Model": name, "Accuracy": accuracy_score(y_test, pred),
                     "Precision": precision_score(y_test, pred, zero_division=0),
                     "Recall": recall_score(y_test, pred), "F1": f1_score(y_test, pred), "ROC AUC": auc})
        cms[name] = confusion_matrix(y_test, pred)
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc.append(pd.DataFrame({"False positive rate": fpr, "True positive rate": tpr,
                                 "Model": name, "AUC": round(auc, 3)}))
    test_results = pd.DataFrame(rows)

    # Decision threshold: chosen from OUT-OF-FOLD probabilities on the training set only, so the
    # test set is still unseen when the threshold is fixed. Rule: the highest threshold whose
    # cross-validated recall is at least RECALL_TARGET (highest = fewest false alarms).
    thresholds = {}
    for name in PROBA_MODELS:
        oof = cross_val_predict(final[name], X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        ok = [t for t in THRESHOLD_GRID if recall_score(y_train, oof >= t) >= RECALL_TARGET]
        thresholds[name] = float(max(ok)) if ok else float(THRESHOLD_GRID[0])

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
                small_acc=small_acc, ablation=ablation, n_test=len(y_test),
                y_test=y_test.to_numpy(), proba_test=proba_test, thresholds=thresholds,
                base_rate=float(y_train.mean()))


@st.cache_resource(show_spinner="Fitting the sleep regressions — first load only…")
def train_sleep():
    """Extension B (regression): predict Sleep_Hours from coffee intake (and, for comparison, everything else)."""
    df = load_data()
    feats = SLEEP_NUM_FEATURES + CATEGORICAL_FEATURES
    X, y = df[feats], df["Sleep_Hours"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    coffee = ["Coffee_Intake"]

    knn_grid = GridSearchCV(Pipeline([("scale", StandardScaler()), ("model", KNeighborsRegressor())]),
                            {"model__n_neighbors": [5, 25, 50, 100, 200]}, cv=cv, scoring="r2"
                            ).fit(X_train[coffee], y_train)
    models = {
        "Baseline (mean)": (DummyRegressor(strategy="mean"), coffee),
        "Linear Regression (coffee only)": (LinearRegression(), coffee),
        "KNN Regression (coffee only)": (knn_grid.best_estimator_, coffee),
        "Linear Regression (all features)": (Pipeline([
            ("prep", make_preprocessor(num=SLEEP_NUM_FEATURES)), ("model", LinearRegression())]), feats),
    }
    rows, fitted = [], {}
    for name, (model, cols) in models.items():
        s = cross_validate(model, X_train[cols], y_train, cv=cv, scoring=["r2", "neg_mean_absolute_error"])
        model.fit(X_train[cols], y_train)
        pred = model.predict(X_test[cols])
        fitted[name] = model
        rows.append({"Model": name, "CV R²": s["test_r2"].mean(),
                     "CV MAE (h)": -s["test_neg_mean_absolute_error"].mean(),
                     "Test MAE (h)": mean_absolute_error(y_test, pred),
                     "Test RMSE (h)": float(np.sqrt(mean_squared_error(y_test, pred))),
                     "Test R²": r2_score(y_test, pred)})

    lin = fitted["Linear Regression (coffee only)"]
    slope, intercept = float(lin.coef_[0]), float(lin.intercept_)
    # 95% bootstrap confidence interval for the slope (training data only)
    rng = np.random.default_rng(RANDOM_STATE)
    xs, ys = X_train["Coffee_Intake"].to_numpy(), y_train.to_numpy()
    boot = [np.polyfit(xs[i], ys[i], 1)[0] for i in (rng.integers(0, len(xs), len(xs)) for _ in range(1000))]
    residuals = ys - lin.predict(X_train[coffee])

    grid = pd.DataFrame({"Coffee_Intake": np.round(np.arange(0, 8.01, 0.1), 1)})
    fit_lines = pd.concat([
        grid.assign(Sleep=lin.predict(grid), Model="Linear Regression"),
        grid.assign(Sleep=fitted["KNN Regression (coffee only)"].predict(grid),
                    Model=f"KNN Regression (k = {knn_grid.best_params_['model__n_neighbors']})")])
    return dict(results=pd.DataFrame(rows), slope=slope, intercept=intercept,
                ci=tuple(np.percentile(boot, [2.5, 97.5])), k=knn_grid.best_params_["model__n_neighbors"],
                residuals=rng.choice(residuals, 400, replace=False), resid_sd=float(residuals.std()),
                fit_lines=fit_lines, n_train=len(y_train), n_test=len(y_test))


@st.cache_data(show_spinner=False)
def coffee_chain(age: int, bmi: float) -> pd.DataFrame:
    """Two-step what-if: coffee -> predicted sleep (linear regression + its typical error) -> RF prediction.

    For each coffee level we simulate 400 people with this age/BMI: their sleep is the regression line
    plus a residual drawn from the training residuals. We then ask the tuned Random Forest (standard 0.5
    rule) whether each simulated person has a health issue and report the share flagged.
    """
    df, reg, rf = load_data(), train_sleep(), train_binary()["final"]["Random Forest (tuned)"]
    profile = {"Age": age, "BMI": bmi, "Heart_Rate": df["Heart_Rate"].median(),
               "Physical_Activity_Hours": df["Physical_Activity_Hours"].median(), "Smoking": 0,
               "Alcohol_Consumption": 0, "Gender": df["Gender"].mode()[0], "Country": df["Country"].mode()[0],
               "Occupation": df["Occupation"].mode()[0]}
    cups = np.round(np.arange(0, 8.01, 0.5), 1)
    sims = pd.concat([pd.DataFrame({**profile, "Coffee_Intake": c, "Sleep_Hours": np.clip(
        reg["intercept"] + reg["slope"] * c + reg["residuals"], 3, 10)}) for c in cups], ignore_index=True)
    sims["Flagged"] = rf.predict(sims[FEATURES])
    return sims.groupby("Coffee_Intake").agg(Flagged=("Flagged", "mean"), Sleep=("Sleep_Hours", "mean"),
                                              Short=("Sleep_Hours", lambda s: (s < 6).mean())).reset_index()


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
  <div class="pills"><span class="pill">Binary classification</span><span class="pill">Threshold &amp; calibration</span>
    <span class="pill">Multi-class severity</span><span class="pill">Regression: coffee → sleep</span></div>
</div>""", unsafe_allow_html=True)

    c = st.columns(4)
    c[0].metric("People", f"{len(df):,}")
    c[1].metric("Variables", "15", help="16 columns minus the ID")
    c[2].metric("Have a health issue", f"{df['Has_Health_Issue'].mean():.1%}")
    c[3].metric("Missing values", "0")

    st.write("")
    card_grid([
        ("The question", "<p>Can a model identify people with a health issue from their coffee intake, "
         "sleep, body measurements and lifestyle? Which factors does it actually rely on — and does coffee "
         "matter at all?</p>"),
        ("The approach", "<ul style='padding-left:1.1rem'>"
         "<li><b>Main:</b> binary classification (issue / no issue) — Baseline, Logistic Regression, "
         "Decision Tree, Random Forest</li>"
         "<li><b>Evaluation:</b> recall-focused threshold and probability calibration</li>"
         "<li><b>Extensions:</b> 3-class severity; regression of sleep on coffee</li></ul>"),
        ("The answer", "<p>Tree models reach <b>≈99% accuracy</b> using only <b>sleep, age and BMI</b>. "
         "Coffee has no direct effect — but each cup goes with <b>≈10 minutes less sleep</b>, so its only "
         "route to health risk is indirect and weak.</p>"),
    ])

    st.subheader("How to use this app")
    card_grid([
        ("Data & Explore", "<p>What is in the dataset, quality checks and first patterns.</p>", 1, "Analysis"),
        ("Model results", "<p>How the four classifiers compare on unseen test data.</p>", 2, "Modelling"),
        ("Threshold & reliability", "<p>Catching more real cases, and whether the scores can be read as "
         "probabilities.</p>", 3, "Modelling"),
        ("Insights", "<p>What the model relies on, and why coffee only <i>looks</i> important.</p>", 4, "Modelling"),
        ("Severity · Coffee → Sleep", "<p>Two extensions: a 3-class model and a regression of sleep on "
         "coffee with a what-if simulator.</p>", 5, "Extensions"),
        ("Try a prediction", "<p>Enter a profile and watch the trained models respond live.</p>", 6, "Demo"),
    ])

    callout("<b>Synthetic data — not medical advice.</b> The dataset is computer-generated, so results describe how "
            "the data was generated, not real human health. It has no mortality outcome, so it cannot predict "
            "early death.", "warn")


def page_data():
    df = load_data()
    raw = df.drop(columns=["Has_Health_Issue", "Status", "Severity"])
    page_header("Data", "Global Coffee Health Dataset (synthetic_coffee_health.csv), Kaggle · one row per person",
                "2 · Data")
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
        callout("All unusual values are physically plausible (age 18–80, BMI 15–38, sleep 3–10 h), so they are "
                "<b>kept</b>. Removing them would remove exactly the higher-risk people we want to detect.")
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
    page_header("Explore", "First look at the patterns before any modelling", "2 · Data — exploration")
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
            chart(alt.Chart(df[[feat, "Status"]]).mark_boxplot(size=60, extent=1.5, median={"color": "#FBF3E3"}).encode(
                x=alt.X("Status:N", sort=["No issue", "Issue"], title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y(f"{feat}:Q", title=LABELS[feat], scale=alt.Scale(zero=False)),
                color=alt.Color("Status:N", scale=ISSUE_COLORS, legend=None)), height=360)
        with c2:
            bins = np.histogram_bin_edges(df[feat], bins=30)
            hist = pd.concat([pd.DataFrame({"x": bins[:-1], "x2": bins[1:],
                                            "People": np.histogram(df.loc[df["Status"] == s, feat], bins)[0],
                                            "Status": s}) for s in ["No issue", "Issue"]])
            chart(alt.Chart(hist).mark_bar(opacity=0.8, stroke="#FBF6EC", strokeWidth=0.5).encode(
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
            color=alt.Color("r:Q", scale=alt.Scale(domain=[-1, 0, 1], range=[OLIVE, "#FBF6EC", MOCHA]),
                            title="r"), tooltip=["A", "B", alt.Tooltip("r:Q", format=".2f")])
              + base.mark_text(fontSize=11).encode(
                  text=alt.Text("r:Q", format=".2f"),
                  color=alt.condition("abs(datum.r) > 0.5", alt.value("#FBF3E3"), alt.value(ESPRESSO))),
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
    page_header("Model results", "Binary question: does the person have a health issue?",
                "3–5 · Method & results")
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
        card_grid([
            ("Preventing data leakage", "<ol style='padding-left:1.1rem'>"
             "<li>Drop redundant/derived columns.</li>"
             "<li>Split <b>80% train / 20% test</b> first, stratified by the target.</li>"
             "<li>Scaling and one-hot encoding live <b>inside a Pipeline</b>, fitted on training data only.</li>"
             "<li>The test set is used <b>once</b>, at the very end.</li></ol>"),
            ("Why these models", "<ul style='padding-left:1.1rem'>"
             "<li><b>Baseline</b> — accuracy without learning; a useful model must beat it.</li>"
             "<li><b>Logistic Regression</b> — simple, interpretable linear model.</li>"
             "<li><b>Decision Tree</b> — readable if-then rules; handles thresholds naturally.</li>"
             "<li><b>Random Forest</b> — many trees averaged; more stable; gives importance.</li></ul>"),
        ], cols=2)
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
    page_header("Insights", "What does the model rely on — and does coffee matter?", "6 · Interpretation")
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
                y=alt.Y("Feature:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False)),
                x=alt.X("Coefficient:Q"),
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
                    color=alt.condition(alt.datum.Rate > 0.5, alt.value("#FBF3E3"), alt.value(ESPRESSO))), height=220)
            st.caption("Read across a row: within the same sleep group, the rate is about the same for every "
                       "coffee level.")
        callout("<b>Conclusion:</b> the raw coffee link exists because <b>heavy coffee drinkers sleep less</b>, and "
                "sleep is what the label depends on. Coffee is a <i>confounded</i> variable: it looks important on "
                "its own, but adds nothing once sleep is known. How strong is the coffee → sleep link itself? "
                "See <b>Coffee → Sleep</b> under <i>Extensions</i>.", "good")


def page_severity():
    df = load_data()
    sev = train_severity()
    r = sev["results"].set_index("Model")
    best = sev["best_name"]
    page_header("Severity", "Three classes: None / Mild / Moderate+Severe",
                "Extension A · Multi-class classification")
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
        st.caption("Tuned settings (GridSearchCV, macro-F1) — " + " · ".join(
            f"{m}: max_depth = {p['model__max_depth']}, min_samples_leaf = {p['model__min_samples_leaf']}"
            for m, p in sev["params"].items()))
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


def page_reliability():
    res = train_binary()
    y, P, T = res["y_test"], res["proba_test"], res["thresholds"]
    rf = "Random Forest (tuned)"
    m05, _ = at_threshold(y, P[rf], 0.5)
    mT, _ = at_threshold(y, P[rf], T[rf])
    fn05, fnT, fp05, fpT = (m05["Missed cases (FN)"], mT["Missed cases (FN)"],
                            m05["False alarms (FP)"], mT["False alarms (FP)"])
    page_header("Threshold & reliability", "Two questions an accuracy score does not answer",
                "5 · Results — evaluation")
    takeaway(f"With the default 0.5 cut-off the Random Forest <b>misses {fn05} people</b> who have a health "
             f"issue. A recall-focused threshold of <b>{T[rf]:.2f}</b>, chosen with cross-validation on the "
             f"training set only, cuts this to <b>{fnT}</b> at the cost of <b>{fpT} false alarms</b>. Its scores "
             "are <b>not calibrated</b>, though: a “15%” does not mean a 15% chance.")
    c = st.columns(4)
    c[0].metric("Missed cases at 0.50", fn05, help="False negatives on the 2,000-person test set")
    c[1].metric(f"Missed cases at {T[rf]:.2f}", fnT, f"{fnT - fn05:+d}", delta_color="inverse")
    c[2].metric(f"False alarms at {T[rf]:.2f}", fpT, f"{fpT - fp05:+d}", delta_color="inverse")
    c[3].metric(f"Recall at {T[rf]:.2f}", f"{mT['Recall']:.1%}", f"{mT['Recall'] - m05['Recall']:+.1%}")

    t1, t2, t3 = st.tabs(["Choosing a threshold", "Are the scores probabilities?", "Method"])
    with t1:
        rows = []
        for name in PROBA_MODELS:
            for rule, t in [("Standard", 0.5), ("Recall-focused", T[name])]:
                rows.append({"Model": name, "Rule": rule, **at_threshold(y, P[name], t)[0]})
        st.markdown("**Standard 0.50 rule vs recall-focused threshold** (test set, 2,000 people)")
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                     column_config={"Threshold": st.column_config.NumberColumn(format="%.2f"),
                                    **{k: st.column_config.NumberColumn(format="%.3f")
                                       for k in ["Accuracy", "Precision", "Recall", "F1"]}})
        st.caption(f"Each recall-focused threshold is the highest cut-off whose cross-validated recall on the "
                   f"training set is at least {RECALL_TARGET:.0%}. Logistic Regression needs a very low cut-off "
                   "to get there, so its false alarms explode: a weak model cannot buy recall cheaply.")

        st.markdown("**Explore the trade-off**")
        c1, c2 = st.columns([3, 2], gap="large")
        with c1:
            name = st.selectbox("Model", PROBA_MODELS, index=2, key="thr_model")
            t = st.slider("Flag as “Issue” when the model score is at least", 0.05, 0.95, T[name], 0.01,
                          key=f"thr_{name}")
            curve = pd.DataFrame([at_threshold(y, P[name], g)[0] for g in THRESHOLD_GRID]).melt(
                id_vars="Threshold", value_vars=["Precision", "Recall"], var_name="Metric", value_name="Score")
            marks = pd.DataFrame({"Threshold": [0.5, T[name], t],
                                  "Mark": ["Standard 0.50", f"Recall-focused {T[name]:.2f}", "Your choice"]})
            lines = alt.Chart(curve).mark_line(strokeWidth=2.5).encode(
                x=alt.X("Threshold:Q", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("Score:Q", scale=alt.Scale(zero=False)),
                color=alt.Color("Metric:N", scale=alt.Scale(domain=["Precision", "Recall"], range=[OLIVE, MOCHA]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["Metric", alt.Tooltip("Threshold:Q", format=".2f"), alt.Tooltip("Score:Q", format=".3f")])
            rules = alt.Chart(marks).mark_rule(strokeWidth=1.6).encode(
                x="Threshold:Q",
                strokeDash=alt.StrokeDash("Mark:N", scale=alt.Scale(
                    domain=list(marks["Mark"]), range=[[4, 4], [8, 3], [1, 0]]), legend=alt.Legend(orient="top", title=None)),
                color=alt.value("#8C7A62"), tooltip=["Mark", alt.Tooltip("Threshold:Q", format=".2f")])
            chart((lines + rules).properties(title=f"{name}: precision and recall vs threshold (test set)"),
                  height=330)
        with c2:
            m, cm = at_threshold(y, P[name], t)
            chart(confusion_chart(cm, ["No issue", "Issue"], f"Confusion matrix at {t:.2f}"))
            k = st.columns(2)
            k[0].metric("Missed cases", m["Missed cases (FN)"])
            k[1].metric("False alarms", m["False alarms (FP)"])
        st.caption("The recommended threshold was fixed before the test set was used. The slider only lets you "
                   "see the trade-off: lower threshold → fewer missed cases, more false alarms.")

    with t2:
        cal = []
        for name in PROBA_MODELS:
            frac, mean_p = calibration_curve(y, P[name], n_bins=10)
            cal.append(pd.DataFrame({"Mean model score": mean_p, "Actual share with issue": frac, "Model": name}))
        cal = pd.concat(cal)
        c1, c2 = st.columns([3, 2], gap="large")
        with c1:
            diag = alt.Chart(pd.DataFrame({"Mean model score": [0, 1], "Actual share with issue": [0, 1]})).mark_line(
                strokeDash=[5, 5], color="#C4BA9A").encode(x="Mean model score:Q", y="Actual share with issue:Q")
            rel = alt.Chart(cal).mark_line(point=alt.OverlayMarkDef(size=60, filled=True), strokeWidth=2.5).encode(
                x=alt.X("Mean model score:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                y=alt.Y("Actual share with issue:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                color=alt.Color("Model:N", scale=PROBA_COLORS, legend=alt.Legend(orient="top", title=None)),
                tooltip=["Model", alt.Tooltip("Mean model score:Q", format=".0%"),
                         alt.Tooltip("Actual share with issue:Q", format=".0%")])
            chart((diag + rel).properties(title="Reliability diagram (test set, 10 score bins)"), height=380)
            st.caption("Dashed line = perfectly calibrated: of everyone given a score of 70%, 70% really have an "
                       "issue. Points above the line mean the model under-states the risk, below means it over-states it.")
        with c2:
            brier = pd.DataFrame([{"Model": n, "Brier score": brier_score_loss(y, P[n])} for n in PROBA_MODELS]
                                 + [{"Model": "No skill (always the base rate)",
                                     "Brier score": brier_score_loss(y, np.full(len(y), res["base_rate"]))}])
            st.markdown("**Brier score** (lower is better)")
            st.dataframe(brier, hide_index=True, use_container_width=True,
                         column_config={"Brier score": st.column_config.NumberColumn(format="%.4f")})
            st.caption("Average squared gap between the score and what actually happened (0 = perfect).")
            pick = st.selectbox("Score distribution for", PROBA_MODELS, index=2, key="cal_pick")
            bins = np.linspace(0, 1, 21)
            hist = pd.concat([pd.DataFrame({"x": bins[:-1], "x2": bins[1:], "Status": s,
                                            "People": np.histogram(P[pick][y == v], bins)[0]})
                              for s, v in [("No issue", 0), ("Issue", 1)]])
            chart(alt.Chart(hist).mark_bar(stroke="#FBF6EC", strokeWidth=0.5).encode(
                x=alt.X("x:Q", bin="binned", title="Model score", axis=alt.Axis(format="%")), x2="x2:Q",
                y=alt.Y("People:Q"), color=alt.Color("Status:N", scale=ISSUE_COLORS,
                                                     legend=alt.Legend(orient="top", title=None)),
                tooltip=["Status", "People", alt.Tooltip("x:Q", format=".0%", title="From")]), height=230)
        mid = ((P[rf] > 0.1) & (P[rf] < 0.9)).mean()
        callout(f"<b>Reading the result.</b> The Random Forest is <b>accurate but under-confident</b>: {mid:.0%} of "
                "its test scores lie between 10% and 90%, yet it is right about 99% of the time. Averaging 300 "
                "shallow trees pulls every score towards the middle. Its ranking (AUC ≈ 1) and its decisions are "
                "fine, but the score should <b>not</b> be read as a risk percentage. The single Decision Tree has "
                "almost pure leaves, so its scores are nearly always 0% or 100%; that works here only because the "
                "data follows simple rules. Logistic Regression is closest to the diagonal in the middle, but it is "
                "the least accurate. The demo page therefore calls them <i>model scores</i>, not probabilities.")

    with t3:
        card_grid([
            ("Why recall?", "<p>Missing someone who has a health issue (false negative) is usually worse than a "
             f"false alarm, which only leads to an extra check. So we ask for <b>recall ≥ {RECALL_TARGET:.0%}</b> "
             "and accept some extra false alarms.</p>"),
            ("Choosing the threshold without leakage", "<ol style='padding-left:1.1rem'>"
             "<li>5-fold <b>out-of-fold</b> scores on the training set: each person is scored by a model that "
             "did not see them.</li><li>Pick the highest threshold with recall ≥ target.</li>"
             "<li>Apply it <b>once</b> to the test set.</li></ol>"),
            ("What calibration means", "<p>If a model gives 100 people a score of 0.7, about 70 of them should "
             "have the issue. The reliability diagram checks this bin by bin; the <b>Brier score</b> sums it up "
             "in one number.</p>"),
        ])


def page_sleep():
    df = load_data()
    reg = train_sleep()
    r = reg["results"].set_index("Model")
    lin, base = r.loc["Linear Regression (coffee only)"], r.loc["Baseline (mean)"]
    mins, (lo, hi) = -reg["slope"] * 60, sorted(-np.array(reg["ci"]) * 60)
    page_header("Coffee → Sleep", "Can coffee intake predict how long someone sleeps, and what does that mean "
                "for health risk?", "Extension B · Regression")
    takeaway(f"Each extra cup of coffee goes with about <b>{mins:.0f} minutes less sleep</b> (95% CI {lo:.0f}–{hi:.0f} "
             f"min). The link is real but <b>weak</b>: coffee explains only <b>{lin['Test R²']:.0%}</b> of the "
             f"variation in sleep, and predictions are off by <b>{lin['Test MAE (h)']:.2f} h</b> on average, barely "
             f"better than always guessing the mean ({base['Test MAE (h)']:.2f} h).")
    c = st.columns(4)
    c[0].metric("Sleep change per cup", f"{reg['slope'] * 60:.1f} min", help="Slope of the linear regression")
    c[1].metric("Test R²", f"{lin['Test R²']:.3f}", help="Share of the variation in sleep explained by coffee")
    c[2].metric("Test MAE", f"{lin['Test MAE (h)']:.2f} h",
                f"{lin['Test MAE (h)'] - base['Test MAE (h)']:+.3f} h vs baseline", delta_color="inverse")
    c[3].metric("Test RMSE", f"{lin['Test RMSE (h)']:.2f} h")

    t1, t2, t3, t4 = st.tabs(["Model comparison", "The relationship", "What-if: coffee → risk", "Method"])
    with t1:
        res = reg["results"].copy()
        res["Model"] = res["Model"].str.replace("KNN Regression (coffee only)",
                                                f"KNN Regression (coffee only, k = {reg['k']})", regex=False)
        st.dataframe(res, hide_index=True, use_container_width=True,
                     column_config={k: st.column_config.NumberColumn(format="%.3f") for k in res.columns[1:]})
        card_grid([
            ("Coffee helps — a little", f"<p>The straight line beats the mean-only baseline, but R² is only "
             f"<b>{lin['Test R²']:.3f}</b>: about 97% of the differences in sleep have nothing to do with coffee.</p>"),
            ("The link is a straight line", f"<p>KNN regression can follow any curve, yet with k chosen by CV "
             f"(k = {reg['k']}) it does <b>no better</b> than the linear model, so there is no hidden non-linear "
             "pattern.</p>"),
            ("Nothing else predicts sleep", "<p>Adding every other feature (age, BMI, activity, country, …) "
             "does not improve R². In this synthetic data, coffee is the <b>only</b> variable linked to sleep.</p>"),
        ])
    with t2:
        c1, c2 = st.columns([3, 2], gap="large")
        with c1:
            dens = pd.DataFrame({"c": (df["Coffee_Intake"] // 0.5) * 0.5, "s": (df["Sleep_Hours"] // 0.5) * 0.5}
                                ).value_counts().rename("People").reset_index()
            dens["c2"], dens["s2"] = dens["c"] + 0.5, dens["s"] + 0.5
            rect = alt.Chart(dens).mark_rect().encode(
                x=alt.X("c:Q", title="Coffee (cups/day)", scale=alt.Scale(domain=[0, 8.5])), x2="c2:Q",
                y=alt.Y("s:Q", title="Sleep (hours/night)", scale=alt.Scale(domain=[3, 10.5])), y2="s2:Q",
                color=alt.Color("People:Q", scale=alt.Scale(range=["#F7EEDB", CARAMEL]), legend=None),
                tooltip=[alt.Tooltip("c:Q", title="Cups from"), alt.Tooltip("s:Q", title="Sleep from"), "People"])
            fits = alt.Chart(reg["fit_lines"]).mark_line(strokeWidth=3).encode(
                x="Coffee_Intake:Q", y="Sleep:Q",
                color=alt.Color("Model:N", scale=alt.Scale(range=[ESPRESSO, "#743014"]),
                                legend=alt.Legend(orient="top", title=None)))
            six = alt.Chart(pd.DataFrame({"y": [6], "label": ["6 h: below this the classifier flags an issue"]}))
            chart((rect + fits + six.mark_rule(strokeDash=[5, 4], color=MOCHA).encode(y="y:Q")
                   + six.mark_text(align="left", dx=4, dy=12, color=MOCHA, fontSize=11).encode(
                       y="y:Q", x=alt.value(4), text="label:N")).resolve_scale(color="independent")
                  .properties(title="Everyone in the data, with the two fitted models"), height=400)
        with c2:
            cg = pd.cut(df["Coffee_Intake"], [-0.1, 1, 2, 3, 4, 10], labels=["0-1", "1-2", "2-3", "3-4", "4+"])
            short = df.groupby(cg, observed=True)["Sleep_Hours"].agg(
                Share=lambda s: (s < 6).mean(), People="size").reset_index(names="Cups")
            short["Cups"] = short["Cups"].astype(str)
            base_c = alt.Chart(short).encode(x=alt.X("Cups:N", title="Cups per day", axis=alt.Axis(labelAngle=0)),
                                             y=alt.Y("Share:Q", axis=alt.Axis(format="%"),
                                                     title="Share sleeping under 6 h", scale=alt.Scale(domain=[0, 0.5])))
            chart((base_c.mark_bar(color=MOCHA, cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
                tooltip=["Cups", alt.Tooltip("Share:Q", format=".1%"), "People"])
                + base_c.mark_text(dy=-8, color=ESPRESSO).encode(text=alt.Text("Share:Q", format=".0%")))
                .properties(title="Short sleep by coffee intake"), height=400)
        st.caption("The cloud is wide and almost flat: heavy drinkers sleep a little less on average, but people "
                   "at every coffee level sleep anywhere from 4 to 9 hours. That is what a low R² looks like. Still, "
                   "the share sleeping under 6 hours, the classifier's main rule, roughly doubles from light to heavy "
                   "drinkers.")
    with t3:
        c1, c2 = st.columns([1, 3], gap="large")
        with c1:
            age = st.slider("Age", 18, 80, 35, key="chain_age")
            bmi = st.slider("BMI", 15.0, 38.0, 24.0, 0.5, key="chain_bmi")
            st.caption("Other inputs fixed at typical values: median heart rate and activity, non-smoker, no "
                       "alcohol, most common gender, country and occupation.")
        curve = coffee_chain(age, bmi)
        grp = df[((df["Age"] > 50) == (age > 50)) & ((df["BMI"] > 30) == (bmi > 30))]
        obs = grp.groupby(pd.cut(grp["Coffee_Intake"], [-0.1, 1, 2, 3, 4, 10]), observed=True).agg(
            Coffee_Intake=("Coffee_Intake", "mean"), Flagged=("Has_Health_Issue", "mean"),
            People=("Has_Health_Issue", "size")).reset_index(drop=True)
        src = alt.Scale(domain=["Two-step model", "Observed in similar people"], range=[MOCHA, CARAMEL])
        with c2:
            line = alt.Chart(curve.assign(Source="Two-step model")).mark_line(strokeWidth=3).encode(
                x=alt.X("Coffee_Intake:Q", title="Coffee (cups/day)"),
                y=alt.Y("Flagged:Q", title="Share flagged with a health issue", axis=alt.Axis(format="%"),
                        scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("Source:N", scale=src, legend=alt.Legend(orient="top", title=None)),
                tooltip=[alt.Tooltip("Coffee_Intake:Q", title="Cups"), alt.Tooltip("Sleep:Q", format=".2f",
                         title="Avg predicted sleep (h)"), alt.Tooltip("Flagged:Q", format=".0%")])
            pts = alt.Chart(obs.assign(Source="Observed in similar people")).mark_point(
                size=110, filled=True).encode(x="Coffee_Intake:Q", y="Flagged:Q", color=alt.Color("Source:N", scale=src),
                                              tooltip=[alt.Tooltip("Coffee_Intake:Q", format=".1f", title="Avg cups"),
                                                       alt.Tooltip("Flagged:Q", format=".0%", title="Issue rate"),
                                                       "People"])
            chart(line + pts, height=340)
        lo_c, hi_c = curve.iloc[0], curve.loc[curve["Coffee_Intake"] == 5.0].iloc[0]
        if age > 50 or bmi > 30:
            callout("This profile is already flagged because of <b>age over 50</b> or <b>BMI over 30</b>, so coffee "
                    "cannot change the prediction: the line stays flat.")
        else:
            callout(f"For this profile, going from <b>0 to 5 cups</b> lowers predicted sleep from "
                    f"<b>{lo_c['Sleep']:.1f} h to {hi_c['Sleep']:.1f} h</b> on average and raises the share flagged "
                    f"from <b>{lo_c['Flagged']:.0%} to {hi_c['Flagged']:.0%}</b>, entirely because more simulated "
                    "people fall under 6 hours of sleep. As a sanity check, the dots show the real issue rate among "
                    "people in the data with the same age/BMI group: they rise in the same way, a few points higher.")
        callout("<b>What-if on synthetic data, not a causal claim.</b> This assumes coffee <i>shifts</i> sleep the "
                "way the regression line says and that nothing else changes. The data shows an association only, "
                "and it is not health advice.", "warn")
    with t4:
        card_grid([
            ("Why regression?", "<p><code>Sleep_Hours</code> is a continuous number, so this is a regression task. "
             "Predicting it from coffee measures the coffee → sleep link directly, the link the classification part "
             "only found indirectly.</p>"),
            ("Models", "<ul style='padding-left:1.1rem'><li><b>Baseline</b>: always predict the mean.</li>"
             "<li><b>Linear Regression</b>: one interpretable slope (minutes per cup).</li>"
             "<li><b>KNN Regression</b>: flexible, k tuned by 5-fold CV; checks for curves.</li>"
             "<li><b>Linear, all features</b>: does anything else predict sleep?</li></ul>"),
            ("Evaluation", f"<p>80/20 split ({reg['n_train']:,} / {reg['n_test']:,}), 5-fold CV on the training "
             "set. <b>MAE</b> = average error in hours; <b>RMSE</b> penalises big misses; <b>R²</b> = share of "
             "variation explained. Slope CI: 1,000 bootstrap resamples of the training rows.</p>"),
            ("Two-step what-if", "<p>For each coffee level we simulate 400 people: sleep = regression line + a "
             "real training residual. The tuned Random Forest (standard 0.5 rule) then classifies each one, and "
             "we plot the share flagged.</p>"),
        ], cols=4)


def page_predict():
    df = load_data()
    res = train_binary()
    sev = train_severity()
    page_header("Try a prediction", "Enter a profile and see what the trained models predict", "Live demo")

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
            rule = st.segmented_control(
                "Decision rule", ["Standard", "Recall-focused"], default="Standard",
                help="Recall-focused uses the lower threshold chosen by cross-validation to catch at least "
                     f"{RECALL_TARGET:.0%} of real cases (see Threshold & reliability).") or "Standard"
    threshold = 0.5 if rule == "Standard" else res["thresholds"][model_name]

    person = pd.DataFrame([{
        "Age": age, "Coffee_Intake": coffee, "Sleep_Hours": sleep, "BMI": bmi, "Heart_Rate": heart,
        "Physical_Activity_Hours": activity, "Smoking": int(smoking), "Alcohol_Consumption": int(alcohol),
        "Gender": gender, "Country": country, "Occupation": occupation}])[FEATURES]
    p_issue = res["final"][model_name].predict_proba(person)[0, 1]
    sev_model = sev["fitted"][sev["best_name"]]
    sev_pred = sev_model.predict(person)[0]
    sev_proba = pd.Series(sev_model.predict_proba(person)[0], index=sev_model.classes_).reindex(SEVERITY_LABELS)

    with right:
        issue = p_issue >= threshold
        bg = f"linear-gradient(135deg, {ESPRESSO}, {MOCHA})" if issue else f"linear-gradient(135deg, #6E6643, {OLIVE})"
        st.markdown(f"""
<div class="verdict" style="background:{bg}">
  <div class="small">Prediction · {model_name} · {rule.lower()} rule</div>
  <div class="big">{'Health issue likely' if issue else 'No health issue'}</div>
  <div class="small">Model score: <b>{p_issue:.0%}</b> · flagged at ≥ {threshold:.0%} · predicted severity:
  <b>{sev_pred}</b></div>
</div>""", unsafe_allow_html=True)
        st.caption("The score ranks people well, but it is not a calibrated probability: see "
                   "*Threshold & reliability*.")
        st.write("")
        st.markdown(f"**Severity probabilities** ({sev['best_name']})")
        colors = dict(zip(SEVERITY_LABELS, [LATTE, CARAMEL, MOCHA]))
        bars = "".join(
            f"<div style='display:flex;align-items:center;gap:.6rem;margin:.35rem 0'>"
            f"<span style='width:8.5rem;font-size:.9rem'>{lab}</span>"
            f"<div style='flex:1;background:#EFE3C8;border-radius:6px;height:1.3rem'>"
            f"<div style='width:{max(p, 0.005) * 100:.1f}%;background:{colors[lab]};height:100%;border-radius:6px'></div></div>"
            f"<span style='width:3rem;text-align:right;font-weight:600'>{p:.0%}</span></div>"
            for lab, p in sev_proba.fillna(0).items())
        st.markdown(bars, unsafe_allow_html=True)
        st.write("")
        st.markdown("**Which rules does this profile trigger?**")
        for on, text in [(sleep < 6, f"Sleep under 6 hours (yours: {sleep:.1f} h)"),
                         (age > 50, f"Age over 50 (yours: {age})"),
                         (bmi > 30, f"BMI over 30 (yours: {bmi:.1f})")]:
            st.markdown(f"<div class='rule {'on' if on else 'off'}'><span class='dot'></span>"
                        f"<span>{text}</span></div>", unsafe_allow_html=True)

    callout("<b>Try this:</b> move only the coffee slider — the prediction barely changes. Then lower sleep below "
            "6 hours. This is the project's main finding in action. <i>Educational demo on synthetic data — "
            "not medical advice.</i>")


def page_conclusion():
    page_header("Conclusion", "Findings, limitations and responsible use", "6–7 · Interpretation & conclusion")
    takeaway("<b>High accuracy does not automatically mean real-world insight.</b> The model has essentially "
             "re-discovered the rules used to generate this synthetic data — understanding <i>why</i> a model "
             "works matters as much as its score.", label="Main lesson")

    t1, t2, t3 = st.tabs(["Findings", "Limitations", "Ethics & responsible use"])
    with t1:
        card_grid([
            ("What we found", "<ul style='padding-left:1.1rem'>"
             "<li>Tree models: ≈99% test accuracy vs 59% baseline and ≈84% Logistic Regression.</li>"
             "<li>Only <b>sleep hours, age and BMI</b> matter; three simple rules explain almost every prediction.</li>"
             "<li>A <b>recall-focused threshold</b> (chosen by CV) cuts missed cases from ≈25 to ≈3 for ≈16 extra "
             "false alarms.</li>"
             "<li>Severity is also predictable (macro-F1 ≈ 0.97); the small Moderate+Severe class is hardest.</li></ul>"),
            ("What about coffee?", "<ul style='padding-left:1.1rem'>"
             "<li>No <b>direct</b> effect: removing coffee from the model changes nothing.</li>"
             "<li>Each cup goes with <b>≈10 minutes less sleep</b>, but coffee explains only <b>≈3%</b> of "
             "sleep (R² ≈ 0.03).</li>"
             "<li>So coffee's only route to risk is <b>indirect and weak</b>, through slightly shorter sleep.</li></ul>"),
            ("Was it surprising?", "<p>Yes. Real health data is never this clean. Together with the very simple "
             "rules, the near-perfect score strongly suggests <code>Health_Issues</code> was generated with "
             "<b>fixed rules</b> on sleep, age and BMI. Also surprising: the most accurate model gives the "
             "<b>least trustworthy probabilities</b>.</p>"),
        ])
    with t2:
        for title, text in [
                ("Synthetic data", "Patterns reflect how the data was generated; results cannot be generalised to real people."),
                ("No mortality outcome", "The data cannot say anything about early death."),
                ("Correlation, not causation", "Even with real data, the model only shows associations. The "
                 "coffee → sleep what-if assumes a causal shift the data cannot prove."),
                ("Uncalibrated scores", "Random Forest scores rank people well but are not calibrated probabilities."),
                ("Vague target", "`Health_Issues` does not say *which* issue; Mild/Moderate have no clinical definition."),
                ("Tiny Severe class", "Only 17 people, so it had to be merged with Moderate."),
                ("Self-reported style variables", "In reality coffee, sleep and activity would be noisy self-reports."),
                ("Redundant variables", "`Sleep_Quality`, `Stress_Level` and `Caffeine_mg` duplicate other columns.")]:
            st.markdown(f"- **{title}** — {text}")
    with t3:
        card_grid([
            ("Privacy", "<p>Synthetic data contains no real people. Real health data would need consent "
             "and anonymisation.</p>"),
            ("Fairness", "<p>The model relies heavily on <b>age</b>. Using age or BMI to flag people "
             "(e.g. insurance or hiring) could be discriminatory.</p>"),
            ("Over-trust", "<p>A high accuracy, or a precise-looking “15%”, could make people trust the model too "
             "much. Its scores are not calibrated and it must not be used as medical advice.</p>"),
            ("Errors matter differently", "<p>Missing someone with a health issue is usually worse than a false "
             "alarm, so we show a <b>recall-focused threshold</b>. Its cost (more false alarms) must be "
             "weighed by people, not by the model.</p>"),
        ], cols=2)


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
                      st.Page(page_reliability, title="Threshold & reliability", url_path="reliability"),
                      st.Page(page_insights, title="Insights", url_path="insights")],
        "Extensions": [st.Page(page_severity, title="Severity", url_path="severity"),
                       st.Page(page_sleep, title="Coffee → Sleep", url_path="sleep")],
        "Demo": [st.Page(page_predict, title="Try a prediction", url_path="predict")],
        "Wrap-up": [st.Page(page_conclusion, title="Conclusion", url_path="conclusion")],
    })
    st.logo(str(Path(__file__).parent / "assets" / "logo.svg"), size="large")
    with st.sidebar:
        st.caption("ML 128-357 · Final project  \nSynthetic data · not medical advice")
    nav.run()


main()
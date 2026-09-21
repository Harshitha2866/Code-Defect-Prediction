import ast
import os
import streamlit as st
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from radon.raw import analyze
from radon.complexity import cc_visit
from radon.metrics import h_visit

MODEL_PATH = "data/defect_model.pkl"
DATA_PATH = "data/defects.csv"

st.set_page_config(
    page_title="Python Defect Risk Predictor",
    layout="wide"
)


@st.cache_resource
def load_or_train_model():
    if os.path.exists(MODEL_PATH):
        model_data = joblib.load(MODEL_PATH)
        return model_data["model"], model_data["features"]

    df = pd.read_csv(DATA_PATH)
    df["defects"] = df["defects"].astype(int)

    X = df.drop(columns=["defects"])
    y = df["defects"]

    X = X.fillna(X.median(numeric_only=True))

    model = RandomForestClassifier(
        n_estimators=700,
        max_depth=20,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    with st.spinner("Preparing the defect prediction model..."):
        model.fit(X, y)

    return model, list(X.columns)


model, feature_names = load_or_train_model()

st.title("Python Defect Risk Predictor")
st.write("Upload a Python file to analyze its code and estimate defect risk.")


def analyze_python_code(code):
    tree = ast.parse(code)
    raw = analyze(code)
    complexity = cc_visit(code)

    max_complexity = max(
        (item.complexity for item in complexity),
        default=0
    )

    total_complexity = sum(
        item.complexity for item in complexity
    )

    h = h_visit(code).total

    n = h.length
    volume = h.volume
    difficulty = h.difficulty
    effort = h.effort
    bugs = h.bugs
    time = h.time

    level = 1 / difficulty if difficulty else 0
    intelligence = volume / difficulty if difficulty else 0

    uniq_op = h.h1
    uniq_opnd = h.h2
    total_op = h.N1
    total_opnd = h.N2

    lines = code.splitlines()

    blank_lines = sum(
        1 for line in lines
        if not line.strip()
    )

    comment_lines = sum(
        1 for line in lines
        if line.strip().startswith("#")
    )

    code_lines = len(lines) - blank_lines - comment_lines

    code_comment_lines = sum(
        1 for line in lines
        if line.strip()
        and "#" in line
        and not line.strip().startswith("#")
    )

    branch_count = sum(
        isinstance(
            node,
            (
                ast.If,
                ast.For,
                ast.AsyncFor,
                ast.While,
                ast.IfExp
            )
        )
        for node in ast.walk(tree)
    )

    return {
        "loc": raw.loc,
        "v(g)": total_complexity,
        "ev(g)": max_complexity,
        "iv(g)": total_complexity,
        "n": n,
        "v": volume,
        "l": level,
        "d": difficulty,
        "i": intelligence,
        "e": effort,
        "b": bugs,
        "t": time,
        "lOCode": code_lines,
        "lOComment": comment_lines,
        "lOBlank": blank_lines,
        "locCodeAndComment": code_comment_lines,
        "uniq_Op": uniq_op,
        "uniq_Opnd": uniq_opnd,
        "total_Op": total_op,
        "total_Opnd": total_opnd,
        "branchCount": branch_count
    }


uploaded_file = st.file_uploader(
    "Upload Python file",
    type=["py"]
)

if uploaded_file:
    try:
        code = uploaded_file.read().decode(
            "utf-8",
            errors="ignore"
        )

        features = analyze_python_code(code)

        st.subheader("Code Analysis")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Lines", features["loc"])
        col2.metric("Code Lines", features["lOCode"])
        col3.metric("Comments", features["lOComment"])
        col4.metric("Blank Lines", features["lOBlank"])

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Complexity",
            round(features["v(g)"], 2)
        )

        col2.metric(
            "Halstead Volume",
            round(features["v"], 2)
        )

        col3.metric(
            "Difficulty",
            round(features["d"], 2)
        )

        col4.metric(
            "Estimated Bugs",
            round(features["b"], 4)
        )

        input_data = pd.DataFrame(
            [[features[name] for name in feature_names]],
            columns=feature_names
        )

        risk_score = model.predict_proba(
            input_data
        )[0][1] * 100

        if risk_score >= 60:
            risk = "HIGH"
        elif risk_score >= 30:
            risk = "MEDIUM"
        else:
            risk = "LOW"

        st.subheader("Defect Risk")

        col1, col2 = st.columns(2)

        col1.metric(
            "Defect Risk Score",
            f"{risk_score:.2f}%"
        )

        col2.metric(
            "Risk Level",
            risk
        )

        importance = pd.DataFrame({
            "Feature": feature_names,
            "Importance": model.feature_importances_,
            "Input Value": [
                features[name]
                for name in feature_names
            ]
        })

        importance = importance.sort_values(
            "Importance",
            ascending=False
        )

        st.subheader("Feature Importance")

        st.dataframe(
            importance.head(10),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Risk score generated by a Random Forest trained on NASA/PROMISE "
            "JM1 software-defect metrics. Python source code is converted "
            "into static software metrics before prediction."
        )

    except SyntaxError as e:
        st.error(f"Invalid Python code: {e}")

    except Exception as e:
        st.error(f"Analysis failed: {e}")
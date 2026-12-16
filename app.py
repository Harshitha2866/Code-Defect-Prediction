import difflib
import ast
import os
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from radon.raw import analyze
from radon.complexity import cc_visit
from radon.metrics import h_visit, mi_visit


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MODEL_PATH = "data/defect_model.pkl"
DATA_PATH = "data/defects.csv"
IMPORTANCE_PATH = "data/feature_importance.csv"

st.set_page_config(
    page_title="Software Quality Analyzer",
    page_icon="🧪",
    layout="wide"
)



# --------------------------------------------------
# CUSTOM THEME
# --------------------------------------------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #E9E5DF !important;
    color: #514D49 !important;
}

/* Main content */
.block-container {
    padding: 2rem 3rem;
    max-width: 100%;
}

/* Headings */
h1, h2, h3, h4, h5, h6 {
    color: #514D49 !important;
    font-weight: 650;
}

/* General text */
p, label, span, li,
.stMarkdown,
.stCaption,
[data-testid="stCaptionContainer"] {
    color: #625C57;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #DAD3C9 !important;
}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #514D49 !important;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: #F5F1EB !important;
    border: 1px solid #DCD4CB;
    border-radius: 15px;
    padding: 18px;
    box-shadow: 0 3px 10px rgba(81,77,73,0.04);
}

div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] p {
    color: #625C57 !important;
}

div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] div {
    color: #514D49 !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 14px;
    background: transparent;
}

.stTabs [data-baseweb="tab"] {
    color: #625C57 !important;
    border-radius: 9px;
    padding: 10px 16px;
}

.stTabs [aria-selected="true"] {
    background-color: #DCD1D0 !important;
    color: #514D49 !important;
}

/* =================================
   FILE UPLOADER - LIGHT THEME
================================= */

/* Entire uploader */
[data-testid="stFileUploader"] {
    background-color: #F5F1EB !important;
    border-radius: 12px !important;
}

/* Upload dropzone */
[data-testid="stFileUploaderDropzone"] {
    background-color: #F5F1EB !important;
    border: 1px dashed #B6A5A7 !important;
    border-radius: 12px !important;
}

/* Dropzone text */
[data-testid="stFileUploaderDropzone"] * {
    color: #514D49 !important;
}

/* Upload button */
[data-testid="stFileUploaderDropzone"] button {
    background-color: #DCD1D0 !important;
    color: #514D49 !important;
    border: 1px solid #B6A5A7 !important;
    border-radius: 8px !important;
}

/* Uploaded file chip */
[data-testid="stFileUploaderFile"],
[data-testid="stFileUploaderFile"] > div {
    background-color: #F5F1EB !important;
    color: #514D49 !important;
    border: 1px solid #DCD4CB !important;
    border-radius: 10px !important;
    box-shadow: none !important;
}

/* Uploaded filename and file size */
[data-testid="stFileUploaderFile"] p,
[data-testid="stFileUploaderFile"] span,
[data-testid="stFileUploaderFile"] small {
    color: #514D49 !important;
    opacity: 1 !important;
}

/* File icon */
[data-testid="stFileUploaderFile"] svg {
    color: #514D49 !important;
    fill: #514D49 !important;
}

/* File uploader pagination */
[data-testid="stFileUploaderPagination"] {
    display: none !important;
}

/* Custom uploaded filename container */
.uploaded-file-name {
    background-color: #F5F1EB !important;
    color: #514D49 !important;
    border: 1px solid #DCD4CB;
    border-radius: 10px;
    padding: 10px 14px;
    margin-top: 8px;
    font-size: 14px;
}

/* Download buttons */
.stDownloadButton button {
    background-color: #DCD1D0 !important;
    color: #514D49 !important;
    border: 1px solid #B6A5A7 !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}

.stDownloadButton button:hover {
    background-color: #CFC0BE !important;
    color: #514D49 !important;
    border-color: #9E8D8D !important;
}

/* Expander */
[data-testid="stExpander"] details {
    background-color: #F5F1EB !important;
    border: 1px solid #DCD4CB !important;
    border-radius: 10px !important;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary * {
    color: #514D49 !important;
}

/* Alerts */
div[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Progress bar */
.stProgress > div > div > div {
    background-color: #9C858D;
}

/* Top header */
header[data-testid="stHeader"] {
    background-color: #E9E5DF !important;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD MACHINE LEARNING MODEL
# --------------------------------------------------

@st.cache_resource
def load_or_train_model():

    if os.path.exists(MODEL_PATH):

        model_data = joblib.load(MODEL_PATH)

        return (
            model_data["model"],
            model_data["features"]
        )

    df = pd.read_csv(DATA_PATH)

    df["defects"] = df["defects"].astype(int)

    X = df.drop(columns=["defects"])
    y = df["defects"]

    X = X.fillna(
        X.median(numeric_only=True)
    )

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

    with st.spinner("Training defect prediction model..."):
        model.fit(X, y)

    return model, list(X.columns)


model, feature_names = load_or_train_model()


# --------------------------------------------------
# FUNCTION-LEVEL ANALYSIS
# --------------------------------------------------

def get_function_details(tree, code_lines):

    details = []

    control_nodes = (
        ast.If,
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.Try,
        ast.With,
        ast.AsyncWith
    )

    if hasattr(ast, "Match"):
        control_nodes += (ast.Match,)

    for node in ast.walk(tree):

        if isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef)
        ):

            end_line = getattr(
                node,
                "end_lineno",
                node.lineno
            )

            function_lines = code_lines[
                node.lineno - 1:end_line
            ]

            line_count = sum(
                1 for line in function_lines
                if line.strip()
            )

            max_depth = 0

            def walk_depth(current, depth):

                nonlocal max_depth

                for child in ast.iter_child_nodes(current):

                    next_depth = depth

                    if isinstance(child, control_nodes):
                        next_depth += 1

                    max_depth = max(
                        max_depth,
                        next_depth
                    )

                    walk_depth(child, next_depth)

            walk_depth(node, 0)

            details.append({
                "Function": node.name,
                "Start line": node.lineno,
                "End line": end_line,
                "Non-empty lines": line_count,
                "Nesting depth": max_depth
            })

    return details


# --------------------------------------------------
# PYTHON CODE ANALYSIS
# --------------------------------------------------

def analyze_python_code(code):

    tree = ast.parse(code)

    raw = analyze(code)

    blocks = cc_visit(code)

    h = h_visit(code).total

    maintainability = mi_visit(
        code,
        multi=True
    )

    max_complexity = max(
        (item.complexity for item in blocks),
        default=0
    )

    total_complexity = sum(
        item.complexity for item in blocks
    )

    lines = code.splitlines()

    blank_lines = sum(
        not line.strip()
        for line in lines
    )

    comment_lines = sum(
        1 for line in lines
        if line.strip().startswith("#")
    )

    code_lines = (
        len(lines)
        - blank_lines
        - comment_lines
    )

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

    level = (
        1 / h.difficulty
        if h.difficulty else 0
    )

    intelligence = (
        h.volume / h.difficulty
        if h.difficulty else 0
    )

    features = {

        "loc": raw.loc,
        "v(g)": total_complexity,
        "ev(g)": max_complexity,
        "iv(g)": total_complexity,
        "n": h.length,
        "v": h.volume,
        "l": level,
        "d": h.difficulty,
        "i": intelligence,
        "e": h.effort,
        "b": h.bugs,
        "t": h.time,
        "lOCode": code_lines,
        "lOComment": comment_lines,
        "lOBlank": blank_lines,
        "locCodeAndComment": code_comment_lines,
        "uniq_Op": h.h1,
        "uniq_Opnd": h.h2,
        "total_Op": h.N1,
        "total_Opnd": h.N2,
        "branchCount": branch_count

    }

    functions = get_function_details(
        tree,
        lines
    )

    complexity_by_name = {}

    for block in blocks:

        complexity_by_name[
            (block.name, block.lineno)
        ] = block.complexity

    for function in functions:

        function["Cyclomatic complexity"] = (
            complexity_by_name.get(
                (
                    function["Function"],
                    function["Start line"]
                ),
                1
            )
        )

    return {
        "features": features,
        "functions": functions,
        "maintainability": maintainability,
        "raw": {
            "loc": raw.loc,
            "sloc": raw.sloc,
            "lloc": raw.lloc,
            "comments": raw.comments,
            "blank": raw.blank
        }
    }


# --------------------------------------------------
# CODE QUALITY SUGGESTIONS
# --------------------------------------------------

def make_suggestions(
    features,
    functions,
    maintainability
):

    suggestions = []

    if features["v(g)"] > 10:

        suggestions.append(
            "Overall cyclomatic complexity is high. "
            "Split complex logic into smaller functions."
        )

    if maintainability < 65:

        suggestions.append(
            "Maintainability Index is relatively low. "
            "Simplify code and reduce dependencies."
        )

    elif maintainability < 85:

        suggestions.append(
            "Review repeated logic and function "
            "responsibilities to improve maintainability."
        )

    for function in functions:

        name = function["Function"]

        if function["Cyclomatic complexity"] > 10:

            suggestions.append(
                f"Function '{name}' at line "
                f"{function['Start line']} has high complexity. "
                "Consider extracting conditional branches."
            )

        if function["Non-empty lines"] > 50:

            suggestions.append(
                f"Function '{name}' at line "
                f"{function['Start line']} is long. "
                "Consider splitting it into smaller functions."
            )

        if function["Nesting depth"] > 3:

            suggestions.append(
                f"Function '{name}' at line "
                f"{function['Start line']} has deep nesting. "
                "Consider guard clauses or helper functions."
            )

    if not suggestions:

        suggestions.append(
            "No issues crossed the current heuristic thresholds."
        )

    return suggestions


# --------------------------------------------------
# GENERATE ANALYSIS REPORT
# --------------------------------------------------

def create_report(
    filename,
    analysis,
    risk_score,
    risk_level,
    suggestions
):

    features = analysis["features"]

    lines = [

        "SOFTWARE QUALITY ANALYSIS REPORT",
        "=" * 36,

        f"File: {filename}",

        "",
        "CODE METRICS",

        f"Total lines: {features['loc']}",
        f"Code lines: {features['lOCode']}",
        f"Comment lines: {features['lOComment']}",
        f"Blank lines: {features['lOBlank']}",

        f"Total complexity: {features['v(g)']}",
        f"Maximum complexity: {features['ev(g)']}",

        f"Halstead volume: {features['v']:.2f}",
        f"Halstead difficulty: {features['d']:.2f}",

        f"Maintainability Index: {analysis['maintainability']:.2f}",

        "",
        "DEFECT RISK",

        f"Risk score: {risk_score:.2f}",
        f"Risk category: {risk_level}",

        "",
        "Note: This is a model score, not a calibrated probability.",
        "The model uses NASA/PROMISE JM1 data.",

        "",
        "FUNCTIONS"

    ]

    for fn in analysis["functions"]:

        lines.append(
            f"{fn['Function']} "
            f"(line {fn['Start line']}): "
            f"complexity={fn['Cyclomatic complexity']}, "
            f"lines={fn['Non-empty lines']}, "
            f"nesting={fn['Nesting depth']}"
        )

    lines.extend([
        "",
        "SUGGESTIONS"
    ])

    lines.extend(
        f"- {item}"
        for item in suggestions
    )

    return "\n".join(lines)

def compare_code_versions(code1, code2):

    analysis1 = analyze_python_code(code1)
    analysis2 = analyze_python_code(code2)

    features1 = analysis1["features"]
    features2 = analysis2["features"]

    lines1 = code1.splitlines()
    lines2 = code2.splitlines()

    matcher = difflib.SequenceMatcher(
        None,
        lines1,
        lines2
    )

    added = 0
    removed = 0

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():

        if tag == "insert":
            added += j2 - j1

        elif tag == "delete":
            removed += i2 - i1

        elif tag == "replace":
            removed += i2 - i1
            added += j2 - j1

    functions1 = {
        f["Function"]: f
        for f in analysis1["functions"]
    }

    functions2 = {
        f["Function"]: f
        for f in analysis2["functions"]
    }

    names1 = set(functions1)
    names2 = set(functions2)

    changed_functions = []

    for name in sorted(names1 & names2):

        old = functions1[name]
        new = functions2[name]

        if old["Cyclomatic complexity"] != new["Cyclomatic complexity"]:

            changed_functions.append({
                "Function": name,
                "Old Complexity": old["Cyclomatic complexity"],
                "New Complexity": new["Cyclomatic complexity"],
                "Change": (
                    new["Cyclomatic complexity"]
                    - old["Cyclomatic complexity"]
                )
            })

    return {
        "old": analysis1,
        "new": analysis2,
        "added_lines": added,
        "removed_lines": removed,
        "added_functions": sorted(names2 - names1),
        "removed_functions": sorted(names1 - names2),
        "changed_functions": changed_functions,
        "metrics": {
            "Lines of Code": features2["loc"] - features1["loc"],
            "Cyclomatic Complexity": features2["v(g)"] - features1["v(g)"],
            "Halstead Volume": features2["v"] - features1["v"],
            "Maintainability Index": (
                analysis2["maintainability"]
                - analysis1["maintainability"]
            )
        }
    }

# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("Software Quality Analyzer")

st.caption(
    "Static Python code analysis, function-level quality "
    "checks and experimental defect-risk assessment."
)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("Analysis")

    st.write(
        "Upload a Python source file to inspect its quality."
    )

    st.info(
        "The analyzer reads source code but does not execute it."
    )

    st.divider()

    st.caption(
        "Model: Random Forest | Dataset: NASA/PROMISE JM1"
    )


# --------------------------------------------------
# FILE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload Python file",
    type=["py"]
)


if not uploaded_file:

    st.markdown("### What this tool analyzes")

    col1, col2, col3 = st.columns(3)

    col1.markdown(
        "**Code Metrics**\n\n"
        "Lines, comments, Halstead metrics and maintainability."
    )

    col2.markdown(
        "**Function Analysis**\n\n"
        "Complexity, function length and nesting depth."
    )

    col3.markdown(
        "**Defect Risk**\n\n"
        "Experimental ML risk score and feature insights."
    )

    st.stop()


# --------------------------------------------------
# MAIN ANALYSIS
# --------------------------------------------------

try:

    code = uploaded_file.read().decode("utf-8")

    analysis = analyze_python_code(code)

    features = analysis["features"]

    functions = analysis["functions"]

    # Prepare prediction data
    input_data = pd.DataFrame(
        [[features[name] for name in feature_names]],
        columns=feature_names
    )

    risk_score = (
        model.predict_proba(input_data)[0][1] * 100
    )

    if risk_score >= 60:

        risk_level = "HIGH"

    elif risk_score >= 30:

        risk_level = "MEDIUM"

    else:

        risk_level = "LOW"

    suggestions = make_suggestions(
        features,
        functions,
        analysis["maintainability"]
    )

    st.success(
        f"Analysis completed: {uploaded_file.name}"
    )


    # --------------------------------------------------
    # OVERVIEW
    # --------------------------------------------------

    st.subheader("Code Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Lines",
        features["loc"]
    )

    col2.metric(
        "Code Lines",
        features["lOCode"]
    )

    col3.metric(
        "Functions",
        len(functions)
    )

    col4.metric(
        "Maintainability",
        f"{analysis['maintainability']:.1f}/100"
    )


    # --------------------------------------------------
    # DEFECT RISK
    # --------------------------------------------------

    st.subheader("Defect Risk Assessment")

    col1, col2, col3 = st.columns([1, 1, 2])

    col1.metric(
        "Risk Score",
        f"{risk_score:.1f}/100"
    )

    col2.metric(
        "Risk Level",
        risk_level
    )

    col3.progress(
        min(max(risk_score / 100, 0), 1)
    )

    st.caption(
        "This score is not a calibrated probability. "
        "The model was trained on NASA/PROMISE JM1 data. "
        "Python metrics are mapped to its feature schema, "
        "and some mappings are approximations."
    )

    # --------------------------------------------------
    # FUNCTION COMPLEXITY CHART
    # --------------------------------------------------

    st.subheader("Function Complexity Overview")

    if functions:

        function_df = pd.DataFrame(functions)

        
        function_df = function_df.sort_values(
            "Cyclomatic complexity",
            ascending=True
        )

        fig, ax = plt.subplots(
            figsize=(8, max(3.5, len(function_df) * 0.4))
        )

        fig.patch.set_facecolor("#F0EBE3")
        ax.set_facecolor("#F0EBE3")

        y_positions = range(len(function_df))
        values = function_df["Cyclomatic complexity"]

        ax.hlines(
            y_positions,
            0,
            values,
            color="#9EAA96",
            linewidth=2.5,
            alpha=0.8
        )

        ax.scatter(
            values,
            y_positions,
            color="#9EAA96",
            s=65,
            zorder=3
        )

        ax.set_yticks(list(y_positions))
        ax.set_yticklabels(
            function_df["Function"],
            fontsize=9,
            color="#625C57"
        )

        ax.set_xlabel("Cyclomatic Complexity", fontsize=9)
        ax.set_ylabel("Functions", fontsize=9)

        ax.set_title(
            "Complexity by Function",
            color="#514D49",
            fontsize=12,
            fontweight="bold",
            pad=12
        )

        ax.set_xlim(0, max(values) + 1)
        ax.tick_params(colors="#625C57")

        ax.grid(
            axis="x",
            color="#DCD4CB",
            linestyle="--",
            alpha=0.7
        )

        ax.set_axisbelow(True)

        for y, value in zip(y_positions, values):
            ax.annotate(
                str(int(value)),
                (value, y),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                color="#514D49"
            )

        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)

        fig.tight_layout()

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)


    else:
        st.info("No functions available for complexity visualization.")


    # --------------------------------------------------
    # TABS
    # --------------------------------------------------

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Code Metrics",
    "Function Analysis",
    "Suggestions",
    "Model Insights",
    "Export",
    "Version Comparison"
    ])


    # ==================================================
    # TAB 1: CODE METRICS
    # ==================================================

    with tab1:

        st.subheader("Code Measurements")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Cyclomatic Complexity",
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

        raw = analysis["raw"]

        raw_df = pd.DataFrame({

            "Metric": [
                "Source Lines",
                "Logical Lines",
                "Code Lines",
                "Comments",
                "Blank Lines"
            ],

            "Count": [
                raw["loc"],
                raw["lloc"],
                features["lOCode"],
                features["lOComment"],
                features["lOBlank"]
            ]

        })

        st.table(
            raw_df.style
            .set_properties(**{
                "background-color": "#F5F1EB",
                "color": "#514D49",
                "border-color": "#DCD4CB"
            })
            .hide(axis="index")
        )

        # Source composition graph
        fig, ax = plt.subplots(figsize=(9, 3.5))

        fig.patch.set_facecolor("#F0EBE3")
        ax.set_facecolor("#F0EBE3")

        bars = ax.barh(
            raw_df["Metric"],
            raw_df["Count"],
            color="#A3AA96",
            height=0.55
        )

        ax.set_xlabel(
            "Number of Lines",
            color="#625C57"
        )

        ax.set_title(
            "Source Code Composition",
            fontsize=15,
            fontweight="bold",
            color="#514D49",
            pad=15
        )

        ax.tick_params(
            colors="#625C57"
        )

        ax.invert_yaxis()

        ax.grid(
            axis="x",
            color="#DCD4CB",
            linestyle="--",
            alpha=0.7
        )

        ax.set_axisbelow(True)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#DCD4CB")

        for bar in bars:

            ax.text(
                bar.get_width(),
                bar.get_y() + bar.get_height() / 2,
                f" {int(bar.get_width())}",
                va="center",
                color="#514D49",
                fontsize=10
            )

        fig.tight_layout()

        st.pyplot(
            fig,
            use_container_width=True
        )

        plt.close(fig)


    # ==================================================
    # TAB 2: FUNCTION ANALYSIS
    # ==================================================

    with tab2:

        st.subheader("Function-Level Analysis")

        if functions:

            function_df = pd.DataFrame(functions)

            st.table(
                function_df.sort_values(
                    "Cyclomatic complexity",
                    ascending=False
                ).style.set_properties(**{
                    "background-color": "#F5F1EB",
                    "color": "#514D49",
                    "border-color": "#DCD4CB"
                }).hide(axis="index")
            )

            risky_functions = function_df[
                (
                    function_df["Cyclomatic complexity"] > 10
                )
                |
                (
                    function_df["Non-empty lines"] > 50
                )
                |
                (
                    function_df["Nesting depth"] > 3
                )
            ]

            if not risky_functions.empty:

                st.warning(
                    f"{len(risky_functions)} function(s) "
                    "crossed one or more review thresholds."
                )

                st.table(
                    risky_functions.style.set_properties(**{
                        "background-color": "#F5F1EB",
                        "color": "#514D49",
                        "border-color": "#DCD4CB"
                    }).hide(axis="index")
                )

            else:

                st.success(
                    "No functions crossed the current review thresholds."
                )

        else:

            st.info(
                "No function or method definitions were found."
            )


    # ==================================================
    # TAB 3: SUGGESTIONS
    # ==================================================

    with tab3:

        st.subheader("Code Improvement Suggestions")

        for index, suggestion in enumerate(
            suggestions,
            start=1
        ):

            st.markdown(
                f"{index}. {suggestion}"
            )

        st.caption(
            "These suggestions use static metric thresholds. "
            "They are review prompts, not proof that a defect exists."
        )


    # ==================================================
    # TAB 4: MODEL INSIGHTS
    # ==================================================

    with tab4:

        st.subheader("Feature Importance")

        if os.path.exists(IMPORTANCE_PATH):

            importance = pd.read_csv(
                IMPORTANCE_PATH
            )

            if {
                "Feature",
                "Mean Importance"
            }.issubset(importance.columns):

                st.caption(
                    "Permutation importance averaged across "
                    "group-aware validation folds. It measures "
                    "the change in validation F1 when a feature "
                    "is shuffled."
                )

                top = importance.head(10).sort_values(
                    "Mean Importance",
                    ascending=True
                )

                # Feature importance graph
                fig, ax = plt.subplots(
                    figsize=(9, 4.5)
                )

                fig.patch.set_facecolor("#F0EBE3")
                ax.set_facecolor("#F0EBE3")

                bars = ax.barh(
                    top["Feature"],
                    top["Mean Importance"],
                    color="#B6A5A7",
                    height=0.6
                )

                ax.set_title(
                    "Top 10 Influential Features",
                    fontsize=15,
                    fontweight="bold",
                    color="#514D49",
                    pad=15
                )

                ax.set_xlabel(
                    "Mean Decrease in F1",
                    color="#625C57"
                )

                ax.tick_params(
                    colors="#625C57"
                )

                ax.grid(
                    axis="x",
                    color="#DCD4CB",
                    linestyle="--",
                    alpha=0.7
                )

                ax.set_axisbelow(True)

                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.spines["left"].set_visible(False)
                ax.spines["bottom"].set_color("#DCD4CB")

                for bar in bars:

                    ax.text(
                        bar.get_width(),
                        bar.get_y() + bar.get_height() / 2,
                        f" {bar.get_width():.4f}",
                        va="center",
                        fontsize=9,
                        color="#514D49"
                    )

                fig.tight_layout()

                st.pyplot(
                    fig,
                    use_container_width=True
                )

                plt.close(fig)

                st.table(
                    importance.head(10).style.set_properties(**{
                        "background-color": "#F5F1EB",
                        "color": "#514D49",
                        "border-color": "#DCD4CB"
                    }).hide(axis="index")
                )

            else:

                st.warning(
                    "Feature importance file has an unexpected format."
                )

        else:

            st.info(
                "Run python src/feature_analysis.py to generate "
                "data/feature_importance.csv."
            )

        # Built-in Random Forest importance
        builtin = pd.DataFrame({

            "Feature": feature_names,

            "Built-in Importance": model.feature_importances_

        }).sort_values(
            "Built-in Importance",
            ascending=False
        )

        with st.expander(
            "Show built-in Random Forest importance"
        ):

            st.table(
                builtin.style.set_properties(**{
                    "background-color": "#F5F1EB",
                    "color": "#514D49",
                    "border-color": "#DCD4CB"
                }).hide(axis="index")
            )


    # ==================================================
    # TAB 5: EXPORT
    # ==================================================

    with tab5:

        st.subheader("Download Analysis Report")

        report = create_report(
            uploaded_file.name,
            analysis,
            risk_score,
            risk_level,
            suggestions
        )

        st.download_button(
            "Download Text Report",
            data=report,
            file_name=(
                f"{os.path.splitext(uploaded_file.name)[0]}"
                "_quality_report.txt"
            ),
            mime="text/plain"
        )

        csv_data = (
            pd.DataFrame(functions).to_csv(index=False)
            if functions
            else "No functions found."
        )

        st.download_button(
            "Download Function Metrics CSV",
            data=csv_data,
            file_name="function_metrics.csv",
            mime="text/csv"
        )



    # ==================================================
    # TAB 6: VERSION COMPARISON
    # ==================================================

    with tab6:

        st.subheader("Compare Code Versions")

        st.write(
            "Upload two Python versions to compare "
            "their code quality."
        )

        col1, col2 = st.columns(2)

        with col1:
            old_file = st.file_uploader(
                "Original Version",
                type=["py"],
                key="old_version"
            )

        with col2:
            new_file = st.file_uploader(
                "Updated Version",
                type=["py"],
                key="new_version"
            )

        if old_file and new_file:

            try:
                old_code = old_file.read().decode("utf-8")
                new_code = new_file.read().decode("utf-8")

                if old_code == new_code:
                    st.info("Both files are identical.")

                else:
                    result = compare_code_versions(
                        old_code,
                        new_code
                    )

                    st.success("Comparison completed!")

                    st.subheader("Code Changes")

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "Lines Added",
                        result["added_lines"]
                    )

                    c2.metric(
                        "Lines Removed",
                        result["removed_lines"]
                    )

                    c3.metric(
                        "Net Change",
                        result["added_lines"]
                        - result["removed_lines"]
                    )

                    st.divider()

                    st.subheader("Quality Comparison")

                    old = result["old"]
                    new = result["new"]

                    comparison_df = pd.DataFrame({
                        "Metric": [
                            "Total Lines",
                            "Cyclomatic Complexity",
                            "Halstead Volume",
                            "Maintainability Index"
                        ],
                        "Original Version": [
                            old["features"]["loc"],
                            old["features"]["v(g)"],
                            round(old["features"]["v"], 2),
                            round(old["maintainability"], 2)
                        ],
                        "Updated Version": [
                            new["features"]["loc"],
                            new["features"]["v(g)"],
                            round(new["features"]["v"], 2),
                            round(new["maintainability"], 2)
                        ]
                    })

                    st.table(
                        comparison_df.style.set_properties(**{
                            "background-color": "#F5F1EB",
                            "color": "#514D49",
                            "border-color": "#DCD4CB"
                        }).hide(axis="index")
                    )

                    st.subheader("Metric Changes")

                    changes = result["metrics"]

                    c1, c2, c3, c4 = st.columns(4)

                    c1.metric(
                        "Lines of Code",
                        f"{changes['Lines of Code']:+.0f}"
                    )

                    c2.metric(
                        "Complexity",
                        f"{changes['Cyclomatic Complexity']:+.0f}"
                    )

                    c3.metric(
                        "Halstead Volume",
                        f"{changes['Halstead Volume']:+.2f}"
                    )

                    c4.metric(
                        "Maintainability",
                        f"{changes['Maintainability Index']:+.2f}"
                    )

                    st.divider()

                    st.subheader("Function Changes")

                    st.write("**Functions Added**")

                    if result["added_functions"]:
                        for name in result["added_functions"]:
                            st.write(f"+ {name}")
                    else:
                        st.write("No new functions.")

                    st.write("**Functions Removed**")

                    if result["removed_functions"]:
                        for name in result["removed_functions"]:
                            st.write(f"- {name}")
                    else:
                        st.write("No functions removed.")

                    st.write("**Changed Function Complexity**")

                    if result["changed_functions"]:
                        st.table(
                            pd.DataFrame(
                                result["changed_functions"]
                            ).style.set_properties(**{
                                "background-color": "#F5F1EB",
                                "color": "#514D49",
                                "border-color": "#DCD4CB"
                            }).hide(axis="index")
                        )
                    else:
                        st.write("No complexity changes detected.")

                    report = [
                        "CODE VERSION COMPARISON REPORT",
                        "=" * 35,
                        f"Original: {old_file.name}",
                        f"Updated: {new_file.name}",
                        f"Lines added: {result['added_lines']}",
                        f"Lines removed: {result['removed_lines']}",
                        "",
                        "METRIC CHANGES"
                    ]

                    for metric, value in changes.items():
                        report.append(
                            f"{metric}: {value:+.2f}"
                        )

                    st.download_button(
                        "Download Comparison Report",
                        data="\n".join(report),
                        file_name="version_comparison.txt",
                        mime="text/plain"
                    )

            except (SyntaxError, UnicodeDecodeError) as e:
                st.error(f"Unable to compare files: {e}")

            except Exception as e:
                st.error(f"Comparison failed: {e}")

        else:
            st.info(
                "Upload both Python files to begin comparison."
            )


# --------------------------------------------------
# ERROR HANDLING
# --------------------------------------------------

except UnicodeDecodeError:

    st.error(
        "The uploaded file could not be decoded as UTF-8."
    )

except SyntaxError as e:

    st.error(
        f"Invalid Python code: {e}"
    )

except Exception as e:

    st.error(
        f"Analysis failed: {e}"
    )

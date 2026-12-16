# Software Quality Analyzer – Code Defect Risk Predictor

A machine learning-based application that analyzes Python source code, evaluates software quality, identifies potential maintainability issues, and estimates defect risk using static code metrics and a Random Forest classifier.

## Overview

**Software Quality Analyzer** is a Streamlit-based application designed to help developers understand and evaluate the quality of their Python code.

It uses Python AST analysis and Radon to extract software metrics and applies a Random Forest model trained on the NASA/PROMISE JM1 software defect dataset to estimate defect risk.

The application also supports comparing two versions of Python code to identify changes in complexity, maintainability, and other quality metrics.

**Note:** The application performs static analysis. It reads source code but does not execute it.

## Features

### 1. Python Code Analysis
- Upload Python source files.
- Extract total lines, code lines, comments, and blank lines.
- Calculate cyclomatic complexity.
- Calculate Halstead metrics.
- Measure maintainability index.
- Display an overview of code quality.

### 2. Defect Risk Assessment
- Estimate defect risk using a Random Forest classifier.
- Display a risk score on a 0–100 scale.
- Classify risk as LOW, MEDIUM, or HIGH.
- Visualize the estimated risk.

### 3. Function-Level Analysis
- Identify functions in the uploaded Python file.
- Calculate individual function complexity.
- Display function start and end lines.
- Measure function length.
- Analyze nesting depth.
- Visualize complexity across functions.

### 4. Code Improvement Suggestions
- Identify functions with high complexity.
- Highlight deeply nested code.
- Identify maintainability concerns.
- Provide suggestions for improving code structure and readability.

### 5. Model Insights
- Display model-related information.
- Visualize influential software metrics.
- Explore permutation feature importance.
- Compare permutation importance with built-in Random Forest feature importance.

### 6. Code Version Comparison
- Upload original and updated Python files.
- Identify lines added and removed.
- Compare software quality metrics.
- Identify added and removed functions.
- Detect changes in function complexity.
- Generate a downloadable comparison report.

### 7. Report Export
- Download code analysis reports in text format.
- Export function-level metrics as CSV.
- Download code version comparison reports.

## Architecture

```text
             Python Source Code
                     |
                     v
              Static Analysis
                AST + Radon
                     |
                     v
              Software Metrics
                     |
                     v
            Random Forest Model
                     |
                     v
             Defect Risk Score
                     |
                     v
              Risk Assessment
                     |
                     v
              Streamlit Dashboard


       Original Python File
                 |
                 v
       Updated Python File
                 |
                 v
          Code Comparison
                 |
                 v
       Quality Metric Comparison
                 |
                 v
         Comparison Report
```

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Interactive web application |
| Pandas | Dataset handling |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Random Forest | Defect-risk estimation |
| Python AST | Source-code analysis |
| Radon | Software metric extraction |
| Matplotlib | Data visualization |
| Joblib | Model serialization |

## Dataset

The machine learning model uses the **NASA/PROMISE JM1 software defect dataset**.

- Dataset size: 13,204 records.
- Input features: 21 software metrics.
- Target variable: `defects`.
- Target classes: defective and non-defective.

The dataset contains more non-defective records than defective records, making class imbalance an important consideration during model evaluation.

## Model Evaluation

The Random Forest model was evaluated using **Stratified Group K-Fold cross-validation** to reduce data leakage caused by duplicate feature records.

| Metric | Score |
|---|---:|
| Accuracy | 78.73% |
| Precision | 36.75% |
| Recall | 46.50% |
| F1-score | 41.06% |
| ROC-AUC | 73.41% |

The F1-score and recall are important evaluation measures because accuracy alone can be misleading when working with an imbalanced dataset.

## Important Model Limitations

- The Random Forest model is trained on the NASA/PROMISE JM1 dataset, not on Python-specific defect data.
- Python source-code metrics are mapped to the JM1 feature schema. Some mappings are approximations.
- The displayed risk score is a model-based assessment, not a calibrated probability that the uploaded code contains defects.
- Risk categories are presentation thresholds and should not be interpreted as validated defect classifications.
- Static analysis identifies potential quality concerns but does not prove that a defect exists.

## Project Structure

```text
Code-Defect-Prediction/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── defects.csv
│   └── feature_importance.csv
│
├── src/
│   ├── code_analyzer.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── evaluate_grouped_model.py
│   ├── compare_baselines.py
│   ├── threshold_analysis.py
│   ├── compare_models.py
│   └── feature_analysis.py
│
└── .streamlit/
    └── config.toml
```

The trained model file is generated or loaded separately and is not required to be committed if it is excluded through `.gitignore`.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Harshitha2866/Code-Defect-Prediction.git
```

### 2. Navigate to the project directory

```bash
cd Code-Defect-Prediction
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## Future Improvements

- Improve defect prediction using Python-specific defect datasets.
- Add support for more programming languages.
- Improve function-level defect analysis.
- Introduce more advanced code-quality recommendations.
- Improve model performance and validation.

## Author

**Harshitha Minnikanti**

B.Tech – Artificial Intelligence and Data Science
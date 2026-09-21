# Code Defect Risk Predictor

A machine learning application that analyzes Python source code using static software metrics and estimates its defect risk.

## Overview

The application accepts a Python source file, extracts software-quality metrics using Python AST analysis and Radon, and passes those metrics to a Random Forest classifier trained on the NASA/PROMISE JM1 software-defect dataset.

The application provides:

- Python source-code analysis
- Lines of code and code/comment statistics
- Cyclomatic complexity
- Halstead metrics
- Estimated software defects
- Defect risk score
- Risk classification
- Model feature importance

## Architecture

```text
Python Source Code
        |
        v
AST + Radon Static Analysis
        |
        v
Software Metrics
        |
        v
Random Forest Classifier
        |
        v
Defect Risk Score
        |
        v
Streamlit Dashboard
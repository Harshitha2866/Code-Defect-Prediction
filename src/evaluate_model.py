import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate


DATA_PATH = "data/defects.csv"


# Load dataset
df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["defects"])
y = df["defects"].astype(int)


# 5-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# Final tuned Random Forest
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


# Evaluation metrics
scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1"
}


# Perform cross-validation
scores = cross_validate(
    model,
    X,
    y,
    cv=cv,
    scoring=scoring,
    n_jobs=-1
)


# Display results
print("\n===== FINAL RANDOM FOREST EVALUATION =====\n")

print(
    f"Accuracy  : {scores['test_accuracy'].mean():.4f} "
    f"+/- {scores['test_accuracy'].std():.4f}"
)

print(
    f"Precision : {scores['test_precision'].mean():.4f} "
    f"+/- {scores['test_precision'].std():.4f}"
)

print(
    f"Recall    : {scores['test_recall'].mean():.4f} "
    f"+/- {scores['test_recall'].std():.4f}"
)

print(
    f"F1        : {scores['test_f1'].mean():.4f} "
    f"+/- {scores['test_f1'].std():.4f}"
)


print("\n===== FINAL MODEL PARAMETERS =====\n")

print("n_estimators     :", model.n_estimators)
print("max_depth        :", model.max_depth)
print("min_samples_split:", model.min_samples_split)
print("min_samples_leaf :", model.min_samples_leaf)
print("max_features     :", model.max_features)
print("class_weight     :", model.class_weight)
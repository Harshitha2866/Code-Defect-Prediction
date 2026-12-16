
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Load dataset
df = pd.read_csv("data/defects.csv")

X = df.drop(columns=["defects"])
y = df["defects"].astype(int)

# Handle missing values
X = X.fillna(X.median(numeric_only=True))

# Group identical feature combinations
groups = pd.MultiIndex.from_frame(X).factorize()[0]

# Cross-validation
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

models = {
    "Dummy Classifier": DummyClassifier(
        strategy="most_frequent"
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=700,
        max_depth=20,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

results = {}

for name, model in models.items():

    y_true_all = []
    y_pred_all = []
    y_prob_all = []

    print(f"\nEvaluating {name}...")

    for train_idx, test_idx in cv.split(X, y, groups):

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        y_true_all.extend(y_test)
        y_pred_all.extend(predictions)
        y_prob_all.extend(probabilities)

    results[name] = {
        "Accuracy": accuracy_score(y_true_all, y_pred_all),
        "Precision": precision_score(
            y_true_all, y_pred_all, zero_division=0
        ),
        "Recall": recall_score(
            y_true_all, y_pred_all, zero_division=0
        ),
        "F1 Score": f1_score(
            y_true_all, y_pred_all, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_true_all, y_prob_all)
    }

# Display comparison
print("\n========== MODEL COMPARISON ==========")

comparison = pd.DataFrame(results).T
print(comparison.round(4))

print("\nEvaluation completed.")

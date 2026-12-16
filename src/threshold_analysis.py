
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Load dataset
df = pd.read_csv("data/defects.csv")

X = df.drop(columns=["defects"])
y = df["defects"].astype(int)

# Handle missing values
X = X.fillna(X.median(numeric_only=True))

# Group identical feature combinations
groups = pd.MultiIndex.from_frame(X).factorize()[0]

# Random Forest model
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

# Group-aware cross-validation
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Store out-of-fold predictions
all_y = []
all_probabilities = []

print("Generating out-of-fold predictions...")

for fold, (train_idx, test_idx) in enumerate(
    cv.split(X, y, groups), start=1
):
    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]

    all_y.extend(y_test.tolist())
    all_probabilities.extend(probabilities.tolist())

    print(f"Fold {fold} completed.")

all_y = np.array(all_y)
all_probabilities = np.array(all_probabilities)

# Test different classification thresholds
thresholds = [0.20, 0.30, 0.40, 0.50, 0.60]

results = []

print("\n========== THRESHOLD COMPARISON ==========")

for threshold in thresholds:

    predictions = (
        all_probabilities >= threshold
    ).astype(int)

    accuracy = accuracy_score(all_y, predictions)
    precision = precision_score(
        all_y, predictions, zero_division=0
    )
    recall = recall_score(
        all_y, predictions, zero_division=0
    )
    f1 = f1_score(
        all_y, predictions, zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        all_y, predictions
    ).ravel()

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "False Positives": fp,
        "False Negatives": fn
    })

comparison = pd.DataFrame(results)

print(comparison.round(4).to_string(index=False))

print("\nAnalysis completed.")

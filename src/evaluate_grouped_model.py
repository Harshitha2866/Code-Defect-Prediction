
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# Load dataset
df = pd.read_csv("data/defects.csv")

X = df.drop(columns=["defects"])
y = df["defects"].astype(int)

# Fill missing values
X = X.fillna(X.median(numeric_only=True))

# Give identical feature combinations the same group ID
groups = pd.MultiIndex.from_frame(X).factorize()[0]

# Model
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

# Group-aware stratified cross-validation
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

all_y = []
all_pred = []
all_prob = []

fold_scores = []

print("Starting group-aware cross-validation...\n")

for fold, (train_idx, test_idx) in enumerate(
    cv.split(X, y, groups), start=1
):
    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    all_y.extend(y_test)
    all_pred.extend(predictions)
    all_prob.extend(probabilities)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    auc = roc_auc_score(y_test, probabilities)

    fold_scores.append([accuracy, precision, recall, f1, auc])

    print(f"Fold {fold}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {auc:.4f}\n")

# Overall out-of-fold evaluation
print("OVERALL GROUP-AWARE RESULTS")

print("Accuracy:", round(accuracy_score(all_y, all_pred), 4))
print("Precision:", round(
    precision_score(all_y, all_pred, zero_division=0), 4
))
print("Recall:", round(
    recall_score(all_y, all_pred, zero_division=0), 4
))
print("F1 Score:", round(
    f1_score(all_y, all_pred, zero_division=0), 4
))
print("ROC-AUC:", round(roc_auc_score(all_y, all_prob), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(all_y, all_pred))

# Average and standard deviation across folds
scores = np.array(fold_scores)
names = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]

print("\nFOLD AVERAGE AND STANDARD DEVIATION")

for i, name in enumerate(names):
    print(
        f"{name}: {scores[:, i].mean():.4f} "
        f"+/- {scores[:, i].std():.4f}"
    )

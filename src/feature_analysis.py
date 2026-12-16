
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.inspection import permutation_importance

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

importance_scores = []

print("Calculating permutation feature importance...\n")

for fold, (train_idx, test_idx) in enumerate(
    cv.split(X, y, groups), start=1
):

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    model.fit(X_train, y_train)

    result = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=5,
        random_state=42,
        scoring="f1",
        n_jobs=-1
    )

    fold_importance = pd.Series(
        result.importances_mean,
        index=X.columns
    )

    importance_scores.append(fold_importance)

    print(f"Fold {fold} completed.")

# Average importance across folds
importance_df = pd.concat(
    importance_scores,
    axis=1
)

importance_summary = pd.DataFrame({
    "Feature": X.columns,
    "Mean Importance": importance_df.mean(axis=1).values,
    "Std Importance": importance_df.std(axis=1).values
})

importance_summary = importance_summary.sort_values(
    by="Mean Importance",
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========")
print(importance_summary.round(5).to_string(index=False))

# Save results
importance_summary.to_csv(
    "data/feature_importance.csv",
    index=False
)

print("\nResults saved to data/feature_importance.csv")

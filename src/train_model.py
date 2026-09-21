import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier

DATA_PATH = "data/defects.csv"
MODEL_PATH = "data/defect_model.pkl"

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

print("Training model...")
model.fit(X, y)

joblib.dump(
    {
        "model": model,
        "features": list(X.columns)
    },
    MODEL_PATH
)

print("Model trained successfully.")
print(f"Features: {len(X.columns)}")
print(f"Samples: {len(X)}")
print(f"Model saved to: {MODEL_PATH}")
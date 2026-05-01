"""
Utility script: re-trains all models from the pipeline and saves each
individually into the models/ directory.  Run once after pipeline.ipynb.
"""
import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# ---------- Load dataset ----------
df = pd.read_csv("ultimate_student_productivity_dataset_5000.csv")
df_processed = df.drop(columns=["student_id"])
df_processed["target"] = df_processed["exam_score"].apply(lambda x: "Pass" if x >= 33 else "Fail")
df_processed = df_processed.drop(columns=["exam_score"])

# ---------- Encode ----------
categorical_cols = ["gender", "academic_level", "internet_quality"]
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df_processed[col] = le.fit_transform(df_processed[col].astype(str))
    label_encoders[col] = le

X = df_processed.drop(columns=["target"])
y = df_processed["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------- Train & save each model ----------
models = {
    "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
    "Random Forest Classifier": RandomForestClassifier(n_estimators=200, random_state=42),
    "Gradient Boosting Classifier": GradientBoostingClassifier(n_estimators=200, random_state=42),
    "Perceptron": Perceptron(random_state=42),
}

os.makedirs("models", exist_ok=True)

for name, model in models.items():
    print(f"Training {name} ...")
    model.fit(X_train_scaled, y_train)
    filename = name.lower().replace(" ", "_") + ".pkl"
    path = os.path.join("models", filename)
    joblib.dump(model, path)
    print(f"  Saved -> {path}")

print("\nAll models saved to models/ directory.")

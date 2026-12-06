# BGWO-based Feature Selection for Diabetes Prediction
# Dataset: Pima Indians Diabetes (diabetes.csv)

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)

# 1. Load and prepare data
df = pd.read_csv("diabetes.csv")
X = df.drop("Outcome", axis=1).copy()
y = df["Outcome"]

for col in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
    X[col] = X[col].replace(0, np.nan)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
features = list(X.columns)

# 2. Fitness function: classification error + number of features
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cache = {}

def fitness(mask):
    cols = [features[i] for i in range(len(mask)) if mask[i] == 1]
    if not cols:
        return 1.0
    key = tuple(mask)
    if key not in cache:
        model = make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced")
        )
        score = cross_val_score(
            model, X_train[cols], y_train, cv=cv, scoring="accuracy"
        ).mean()
        cache[key] = 0.9 * (1 - score) + 0.1 * len(cols) / len(features)
    return cache[key]

# 3. Binary Grey Wolf Optimization
def BGWO(wolves=10, iterations=15):
    n = len(features)
    pos = np.random.uniform(-1, 1, (wolves, n))
    best, second, third = [None] * 3
    best_score, second_score, third_score = [float("inf")] * 3
    history = []

    for t in range(iterations):
        for p in pos:
            mask = (1 / (1 + np.exp(-np.clip(p, -50, 50))) >= 0.5).astype(int)
            if mask.sum() == 0:
                mask[np.argmax(np.abs(p))] = 1
            score = fitness(mask)

            if score < best_score:
                third, third_score = second, second_score
                second, second_score = best, best_score
                best, best_score = p.copy(), score
            elif score < second_score:
                third, third_score = second, second_score
                second, second_score = p.copy(), score
            elif score < third_score:
                third, third_score = p.copy(), score

        a = 2 - 2 * t / max(1, iterations - 1)
        for i in range(wolves):
            updates = []
            for leader in [best, second, third]:
                r1, r2 = np.random.rand(n), np.random.rand(n)
                A, C = 2 * a * r1 - a, 2 * r2
                updates.append(leader - A * np.abs(C * leader - pos[i]))
            pos[i] = np.mean(updates, axis=0)

        pos = np.clip(pos, -6, 6)
        history.append(best_score)
        print(f"Iteration {t+1}: best fitness = {best_score:.4f}")

    mask = (1 / (1 + np.exp(-np.clip(best, -50, 50))) >= 0.5).astype(int)
    if mask.sum() == 0:
        mask[np.argmax(np.abs(best))] = 1
    return mask, history

np.random.seed(42)
selected_mask, history = BGWO()
selected_features = [features[i] for i in range(len(features)) if selected_mask[i]]
print("\nSelected features:", selected_features)

# 4. Compare classifiers with all features and selected features
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "SVM": SVC(probability=True, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                            random_state=42)
}

def evaluate(model, cols):
    pipe = make_pipeline(SimpleImputer(strategy="median"),
                         StandardScaler(), model)
    pipe.fit(X_train[cols], y_train)
    pred = pipe.predict(X_test[cols])
    prob = pipe.predict_proba(X_test[cols])[:, 1]
    return {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Diabetic Recall": recall_score(y_test, pred, zero_division=0),
        "F1-score": f1_score(y_test, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, prob),
        "Features": len(cols)
    }

rows = []
for name, model in models.items():
    for scenario, cols in [("All features", features),
                           ("BGWO features", selected_features)]:
        rows.append({"Classifier": name, "Scenario": scenario,
                     **evaluate(model, cols)})

results = pd.DataFrame(rows)
print("\nResults:\n", results.to_string(index=False))
results.to_csv("model_comparison.csv", index=False)
pd.DataFrame({"Feature": features, "Selected": selected_mask}).to_csv(
    "selected_features.csv", index=False
)
pd.DataFrame({"Iteration": range(1, len(history)+1),
              "Best fitness": history}).to_csv("gwo_convergence.csv", index=False)

print("\nSaved: model_comparison.csv, selected_features.csv, gwo_convergence.csv")

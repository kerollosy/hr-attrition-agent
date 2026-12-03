import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "data/raw/ibm_hr_attrition.csv"
MODEL_PATH = "artifacts/attrition_model.joblib"

NUMERIC_FEATURES = [
    "JobSatisfaction",
    "WorkLifeBalance",
    "MonthlyIncome",
    "YearsAtCompany",
    "YearsSinceLastPromotion",
]
CATEGORICAL_FEATURES = ["OverTime", "JobRole", "Department"]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "Attrition"

df = pd.read_csv(DATA_PATH)
print(df[TARGET_COLUMN].value_counts(normalize=True))  # check class balance

df[TARGET_COLUMN] = df[TARGET_COLUMN].map({"Yes": 1, "No": 0})
X, y = df[FEATURE_COLUMNS], df[TARGET_COLUMN]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

pre = ColumnTransformer(
    [
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ]
)

model = Pipeline(
    [
        ("pre", pre),
        (
            "clf",
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        ),
    ]
)
model.fit(X_train, y_train)

pred = model.predict(X_test)
proba = model.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, pred)
roc_auc = roc_auc_score(y_test, proba)

print(f"Accuracy: {acc:.3f}")
print(f"ROC-AUC: {roc_auc:.3f}\n")
print(classification_report(y_test, pred))

joblib.dump(model, MODEL_PATH)
print("Saved to", MODEL_PATH)

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss, brier_score_loss, classification_report
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from xgboost import XGBClassifier

df = pd.read_csv("ra_training_dataset.csv")

df = df[df["label"].isin([0, 1])]
df["label"] = df["label"].astype(int)

df["primary_completion_date"] = pd.to_datetime(
    df["primary_completion_date"],
    errors="coerce"
)

df["primary_completion_year"] = df["primary_completion_date"].dt.year

features = [
    "phase",
    "status",
    "sponsor",
    "enrollment",
    "population_segment",
    "endpoint_intent",
    "comparator_type",
    "primary_completion_year",
]

X = df[features]
y = df["label"]

categorical_features = [
    "phase",
    "status",
    "sponsor",
    "population_segment",
    "endpoint_intent",
    "comparator_type",
]

numeric_features = [
    "enrollment",
    "primary_completion_year",
]

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", categorical_transformer, categorical_features),
        ("numeric", numeric_transformer, numeric_features),
    ]
)

model = XGBClassifier(
    n_estimators=200,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42,
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model),
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y,
)

pipeline.fit(X_train, y_train)

preds = pipeline.predict(X_test)
probs = pipeline.predict_proba(X_test)[:, 1]

print("\nModel Results")
print("Accuracy:", accuracy_score(y_test, preds))
print("ROC AUC:", roc_auc_score(y_test, probs))
print("Log Loss:", log_loss(y_test, probs))
print("Brier Score:", brier_score_loss(y_test, probs))

print("\nClassification Report")
print(classification_report(y_test, preds))

joblib.dump(pipeline, "ra_xgboost_pos_model.pkl")

print("\nSaved model as ra_xgboost_pos_model.pkl")
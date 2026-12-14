
import pandas as pd
import joblib
import re

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


DATASET_PATH = Path(
    "datasets/vehicle_intent/vehicle_intent_dataset.csv"
)

MODEL_DIR = Path("models/vehicle_intent")

MODEL_PATH = MODEL_DIR / "vehicle_intent_model.pkl"

EXPECTED_INTENTS = {
    "insurance_claim",
    "damage_repair",
    "service_booking",
    "repair_inquiry",
    "service_status",
    "mechanical_issue",
    "general_inquiry"
}

RANDOM_STATE = 42


def clean_text(text):

    text = str(text).lower().strip()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


print("\nLoading Vehicle Intent Dataset...")

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

df = pd.read_csv(DATASET_PATH)

required_columns = ["text", "intent"]

for column in required_columns:

    if column not in df.columns:
        raise ValueError(
            f"Missing required column: {column}"
        )

df = df.dropna(
    subset=["text", "intent"]
).copy()

df["text"] = df["text"].apply(clean_text)

df["intent"] = (
    df["intent"]
    .astype(str)
    .str.strip()
    .str.lower()
)

df = df[
    (df["text"].str.len() > 0)
    & (df["intent"].str.len() > 0)
].drop_duplicates(
    subset=["text", "intent"]
)


actual_intents = set(df["intent"].unique())

unknown_intents = actual_intents - EXPECTED_INTENTS

missing_intents = EXPECTED_INTENTS - actual_intents

if unknown_intents:
    raise ValueError(
        f"Unexpected intent labels: {unknown_intents}"
    )

if missing_intents:
    raise ValueError(
        f"Missing intent categories: {missing_intents}"
    )

print("\nDataset shape:", df.shape)

print("\nIntent Distribution:")
print(df["intent"].value_counts())


X = df["text"]
y = df["intent"]

if y.value_counts().min() < 2:
    raise ValueError(
        "Each intent requires at least two examples."
    )

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.35,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


print("\nBuilding TF-IDF + Logistic Regression...")

model = Pipeline([

    (
        "tfidf",
        TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=10000,
            min_df=1,
            sublinear_tf=True
        )
    ),

    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        )
    )

])


print("\nStarting Vehicle Intent Training...")

model.fit(X_train, y_train)

print("\nTraining completed successfully!")


print("\nEvaluating Vehicle Intent Model...")

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

print("\n========== MODEL RESULTS ==========")

print("Accuracy:", round(accuracy, 4))

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        predictions,
        labels=sorted(EXPECTED_INTENTS)
    )
)


MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(
    model,
    MODEL_PATH
)

print("\nVehicle Intent Model saved successfully!")

print("Model location:", MODEL_PATH.resolve())

print("\n========== TRAINING COMPLETE ==========")

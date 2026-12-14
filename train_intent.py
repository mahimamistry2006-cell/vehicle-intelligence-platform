
import pandas as pd
import re
import joblib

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
    "datasets/customer_support/customer_support_tickets.csv"
)

MODEL_DIR = Path("models/intent_classifier")
MODEL_PATH = MODEL_DIR / "intent_model.pkl"

TEST_SIZE = 0.20
RANDOM_STATE = 42


def clean_text(text):

    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()



print("\nLoading Customer Support Dataset...")

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

df = pd.read_csv(DATASET_PATH)

required_columns = [
    "Ticket Description",
    "Ticket Subject",
    "Ticket Type"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")

df = df.dropna(
    subset=["Ticket Description", "Ticket Type"]
).copy()

df["text"] = (
    df["Ticket Subject"].fillna("").astype(str)
    + " "
    + df["Ticket Description"].fillna("").astype(str)
)

df["text"] = df["text"].apply(clean_text)

df["label"] = (
    df["Ticket Type"]
    .astype(str)
    .str.strip()
    .str.lower()
)

df = df[
    (df["text"].str.len() > 0)
    & (df["label"].str.len() > 0)
].copy()

df = df.drop_duplicates(
    subset=["text", "label"]
)

print("\nDataset shape:", df.shape)

print("\nIntent categories:")
print(df["label"].value_counts())

X = df["text"]
y = df["label"]

if y.nunique() < 2:
    raise ValueError("At least two intent classes are required.")

if y.value_counts().min() < 2:
    raise ValueError(
        "Every intent needs at least two samples for stratified splitting."
    )

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


print("\nBuilding TF-IDF + Logistic Regression...")

pipeline = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=15000,
            min_df=2,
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


print("\nStarting Intent Classification Training...")

pipeline.fit(X_train, y_train)

print("\nTraining completed successfully!")


print("\nEvaluating model...")

predictions = pipeline.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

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

print(confusion_matrix(
    y_test,
    predictions,
    labels=pipeline.classes_
))

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(pipeline, MODEL_PATH)

print("\nModel saved successfully!")

print("Model path:", MODEL_PATH.resolve())

print("\n========== TRAINING COMPLETE ==========")

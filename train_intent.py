
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATASET_PATH = Path("datasets/customer_support/clean_customer_support.csv")

MODEL_DIR = Path("models/intent_classifier")
MODEL_PATH = MODEL_DIR / "intent_model.pkl"

print("Loading dataset...")

df = pd.read_csv(DATASET_PATH)

df = df.dropna(subset=["text", "label"]).copy()

df["text"] = df["text"].astype(str).str.lower().str.strip()
df["label"] = df["label"].astype(str).str.lower().str.strip()

# Remove empty records
df = df[(df["text"] != "") & (df["label"] != "")]

# Remove conflicting texts
conflicts = df.groupby("text")["label"].nunique()
conflict_texts = conflicts[conflicts > 1].index

df = df[~df["text"].isin(conflict_texts)].copy()

# Remove duplicates
df = df.drop_duplicates(subset=["text"])

print("Clean dataset shape:", df.shape)
print(df["label"].value_counts())

X = df["text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

pipeline = Pipeline([
    ("features", FeatureUnion([
        ("word", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=20000,
            sublinear_tf=True,
            min_df=2
        )),
        ("char", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            max_features=15000,
            min_df=2
        ))
    ])),
    ("classifier", LogisticRegression(
        C=2.0,
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])

print("\nTraining model...")

pipeline.fit(X_train, y_train)

predictions = pipeline.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n========== RESULTS ==========")
print("Accuracy:", round(accuracy, 4))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test,
    predictions,
    labels=pipeline.classes_
))

MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(pipeline, MODEL_PATH)

print("\nModel saved:", MODEL_PATH)
print("Training completed!")

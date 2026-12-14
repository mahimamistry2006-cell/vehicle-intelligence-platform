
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
    f1_score
)
from sklearn.dummy import DummyClassifier


DATASET_PATH = Path(
    "datasets/customer_support/customer_support_tickets.csv"
)

MODEL_DIR = Path("models/intent_classifier")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


def clean_text(text):

    text = str(text).lower()

    text = re.sub(
        r"\{[^}]*\}",
        " ",
        text
    )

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

print("\nLoading dataset...")

df = pd.read_csv(DATASET_PATH)

df = df.dropna(
    subset=["Ticket Type", "Ticket Subject", "Ticket Description"]
).copy()

df["label"] = (
    df["Ticket Type"]
    .astype(str)
    .str.strip()
    .str.lower()
)

df["subject"] = df["Ticket Subject"].apply(clean_text)

df["description"] = df["Ticket Description"].apply(clean_text)

df["combined"] = (
    df["subject"] + " " + df["description"]
).str.strip()

df = df[
    (df["subject"].str.len() > 0)
    & (df["description"].str.len() > 0)
]

y = df["label"]

X_train_idx, X_test_idx = train_test_split(
    df.index,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

y_train = y.loc[X_train_idx]
y_test = y.loc[X_test_idx]

baseline = DummyClassifier(strategy="most_frequent")

baseline.fit(
    pd.DataFrame({"x": [0] * len(y_train)}),
    y_train
)

baseline_predictions = baseline.predict(
    pd.DataFrame({"x": [0] * len(y_test)})
)

print("\nBaseline Accuracy:",
      round(accuracy_score(y_test, baseline_predictions), 4))

experiments = {
    "subject": df["subject"],
    "description": df["description"],
    "combined": df["combined"]
}

results = []

for name, features in experiments.items():

    print("\n" + "=" * 50)
    print("Training:", name)

    X_train = features.loc[X_train_idx]
    X_test = features.loc[X_test_idx]

    model = Pipeline([

        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=20000,
                min_df=2,
                sublinear_tf=True
            )
        ),

        (
            "classifier",
            LogisticRegression(
                max_iter=1500,
                class_weight="balanced",
                random_state=RANDOM_STATE
            )
        )
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    results.append({
        "name": name,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "model": model
    })


results.sort(
    key=lambda x: x["macro_f1"],
    reverse=True
)

best = results[0]

print("\n========== MODEL COMPARISON ==========")

for item in results:

    print(
        item["name"],
        "| Accuracy:",
        round(item["accuracy"], 4),
        "| Macro F1:",
        round(item["macro_f1"], 4)
    )

print("\nBest model:", best["name"])

joblib.dump(
    best["model"],
    MODEL_DIR / "intent_model_v2.pkl"
)

print("\nBest model saved successfully!")

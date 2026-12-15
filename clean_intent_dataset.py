
import pandas as pd
import re
from pathlib import Path

INPUT_PATH = Path(
    "datasets/customer_support/customer_support_tickets.csv"
)

OUTPUT_PATH = Path(
    "datasets/customer_support/clean_customer_support.csv"
)

df = pd.read_csv(INPUT_PATH)

def clean_description(text):

    text = str(text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Remove exact repeated sentences
    sentences = re.split(r"(?<=[.!?])\s+", text)

    unique_sentences = []
    seen = set()

    for sentence in sentences:

        sentence = sentence.strip()

        if not sentence:
            continue

        key = sentence.lower()

        if key not in seen:
            seen.add(key)
            unique_sentences.append(sentence)

    return " ".join(unique_sentences)


# Combine subject and description
df["text"] = (
    df["Ticket Subject"].fillna("").astype(str)
    + " "
    + df["Ticket Description"].fillna("").astype(str)
)

df["text"] = df["text"].apply(clean_description)

df["label"] = (
    df["Ticket Type"]
    .astype(str)
    .str.strip()
    .str.lower()
)

# Remove empty records only
df = df[
    (df["text"].str.strip() != "")
    & (df["label"].str.strip() != "")
].copy()

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

df[["text", "label"]].to_csv(
    OUTPUT_PATH,
    index=False
)

print("Cleaning completed!")
print("Original records:", len(pd.read_csv(INPUT_PATH)))
print("Cleaned records:", len(df))
print("Output:", OUTPUT_PATH)

print("\nIntent distribution:")
print(df["label"].value_counts())

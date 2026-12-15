
import pandas as pd
import re

DATASET_PATH = "datasets/customer_support/customer_support_tickets.csv"

df = pd.read_csv(DATASET_PATH)

def inspect_text(text):
    text = str(text)

    issues = []

    if "{product_purchased}" in text:
        issues.append("Product placeholder")

    if re.search(r"billing zip code|website address", text, re.I):
        issues.append("Unrelated information candidate")

    if len(text.strip()) < 20:
        issues.append("Very short description")

    sentences = [
        s.strip().lower()
        for s in re.split(r"[.!?\n]+", text)
        if s.strip()
    ]

    if len(sentences) != len(set(sentences)):
        issues.append("Repeated sentences")

    return issues


df["noise_issues"] = df["Ticket Description"].apply(inspect_text)

noisy = df[df["noise_issues"].apply(len) > 0]

print("Total records:", len(df))
print("Records with possible noise:", len(noisy))

print("\n========== NOISY SAMPLE ==========")

for _, row in noisy.head(15).iterrows():

    print("\nIntent:", row["Ticket Type"])
    print("Subject:", row["Ticket Subject"])
    print("Issues:", row["noise_issues"])
    print("Description:", row["Ticket Description"][:400])
    print("-" * 60)

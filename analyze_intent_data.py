
import pandas as pd

DATASET_PATH = (
    "datasets/customer_support/customer_support_tickets.csv"
)

df = pd.read_csv(DATASET_PATH)

print("\n========== DATA QUALITY ANALYSIS ==========")

print("\n1. Ticket Type Distribution")
print(df["Ticket Type"].value_counts())

print("\n2. Ticket Subject Distribution")

print(
    pd.crosstab(
        df["Ticket Type"],
        df["Ticket Subject"]
    )
)

print("\n3. Sample Customer Messages")

for category in sorted(df["Ticket Type"].dropna().unique()):

    print("\nCATEGORY:", category)

    samples = df[
        df["Ticket Type"] == category
    ].sample(
        min(5, len(df[df["Ticket Type"] == category])),
        random_state=42
    )

    for _, row in samples.iterrows():

        print("\nSubject:", row["Ticket Subject"])

        print(
            "Description:",
            str(row["Ticket Description"])[:350]
        )

print("\n4. Duplicate Descriptions")

print(
    df["Ticket Description"].duplicated().sum()
)

print("\n5. Unique Subjects")

print(
    df["Ticket Subject"].nunique()
)

print("\n6. Missing Values")

print(df.isnull().sum())

print("\n========== ANALYSIS COMPLETE ==========")

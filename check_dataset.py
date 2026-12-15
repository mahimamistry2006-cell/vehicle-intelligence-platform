
import pandas as pd

DATASET_PATH = "datasets/customer_support/customer_support_tickets.csv"

df = pd.read_csv(DATASET_PATH)

print("\n========== DATASET QUALITY CHECK ==========")

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Descriptions:")
print(df["Ticket Description"].duplicated().sum())

print("\nTicket Type Distribution:")
print(df["Ticket Type"].value_counts())

print("\nSample Customer Messages:")

for i, row in df.head(10).iterrows():
    print("\nIntent:", row["Ticket Type"])
    print("Subject:", row["Ticket Subject"])
    print("Description:", row["Ticket Description"][:300])
    print("-" * 60)

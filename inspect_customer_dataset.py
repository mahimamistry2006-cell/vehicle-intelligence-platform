
import pandas as pd

DATASET_PATH = "datasets/customer_support/customer_support_tickets.csv"

df = pd.read_csv(DATASET_PATH)

print("Dataset shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 10 records:")
print(df.head(10).to_string())

print("\nMissing values:")
print(df.isnull().sum())

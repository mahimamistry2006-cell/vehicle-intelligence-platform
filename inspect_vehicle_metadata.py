import pandas as pd
from pathlib import Path

DATASET_DIR = Path("datasets/vehicle_metadata")

csv_files = [
    "car details from car dek.csv",
    "car details v3.csv",
    "car data.csv",
    "car details v4.csv"
]

for filename in csv_files:

    file_path = DATASET_DIR / filename

    print("\n" + "=" * 65)
    print("FILE:", filename)
    print("=" * 65)

    if not file_path.exists():
        print("File not found!")
        continue

    try:
        df = pd.read_csv(file_path)

        print("\nDataset Shape:", df.shape)

        print("\nColumns:")
        print(df.columns.tolist())

        print("\nFirst 5 Records:")
        print(df.head().to_string())

        print("\nMissing Values:")
        print(df.isnull().sum())

        print("\nDuplicate Records:", df.duplicated().sum())

    except Exception as error:
        print("Error:", error)

print("\n========== INSPECTION COMPLETED ==========")

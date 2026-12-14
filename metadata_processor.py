
import pandas as pd
from pathlib import Path


class VehicleMetadataProcessor:

    def __init__(
        self,
        dataset_path="datasets/vehicle_metadata/car details v4.csv"
    ):

        self.dataset_path = Path(dataset_path)

        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {self.dataset_path}"
            )

        self.df = pd.read_csv(self.dataset_path)

        print("Vehicle Metadata Processor initialized!")
        print("Dataset records:", len(self.df))

        self.prepare_data()

    def prepare_data(self):

        self.df.columns = self.df.columns.str.strip()

        self.df["Make"] = self.df["Make"].astype(str).str.strip()

        self.df["Model"] = self.df["Model"].astype(str).str.strip()

        self.df["Year"] = pd.to_numeric(
            self.df["Year"],
            errors="coerce"
        )

        self.df["Price"] = pd.to_numeric(
            self.df["Price"],
            errors="coerce"
        )

        self.df["Kilometer"] = pd.to_numeric(
            self.df["Kilometer"],
            errors="coerce"
        )

        print("\nMetadata preprocessing completed!")

    def search_vehicle(self, make=None, model=None):

        results = self.df.copy()

        if make:

            results = results[
                results["Make"].str.contains(
                    make,
                    case=False,
                    na=False,
                    regex=False
                )
            ]

        if model:

            results = results[
                results["Model"].str.contains(
                    model,
                    case=False,
                    na=False,
                    regex=False
                )
            ]

        return results

    def get_vehicle_details(self, make, model):

        results = self.search_vehicle(
            make=make,
            model=model
        )

        if results.empty:
            return {
                "found": False,
                "message": "Vehicle not found in metadata dataset."
            }

        vehicle = results.iloc[0]

        return {
            "found": True,
            "make": vehicle["Make"],
            "model": vehicle["Model"],
            "year": int(vehicle["Year"])
                if pd.notna(vehicle["Year"]) else None,
            "price": float(vehicle["Price"])
                if pd.notna(vehicle["Price"]) else None,
            "kilometers_driven": int(vehicle["Kilometer"])
                if pd.notna(vehicle["Kilometer"]) else None,
            "fuel_type": vehicle["Fuel Type"],
            "transmission": vehicle["Transmission"],
            "owner": vehicle["Owner"],
            "location": vehicle["Location"],
            "color": vehicle["Color"],
            "engine": vehicle["Engine"],
            "drivetrain": vehicle["Drivetrain"],
            "seating_capacity": vehicle["Seating Capacity"]
        }


if __name__ == "__main__":

    processor = VehicleMetadataProcessor()

    print("\n========== VEHICLE SEARCH TEST ==========")

    result = processor.get_vehicle_details(
        make="Honda",
        model="Amaze"
    )

    import json

    print(json.dumps(result, indent=4, default=str))

    print("\n========== TEST COMPLETED ==========")


from metadata_processor import VehicleMetadataProcessor
import json

processor = VehicleMetadataProcessor()

test_vehicles = [
    ("Honda", "Amaze"),
    ("Maruti Suzuki", "Swift"),
    ("Hyundai", "i10"),
    ("Toyota", "Innova")
]

for make, model in test_vehicles:

    print("\n===================================")
    print("Testing:", make, model)

    result = processor.get_vehicle_details(
        make,
        model
    )

    print(
        json.dumps(
            result,
            indent=4,
            default=str
        )
    )

print("\nALL METADATA TESTS COMPLETED!")

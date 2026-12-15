
from pathlib import Path
from ultralytics import YOLO


# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Model paths
VEHICLE_MODEL_PATH = BASE_DIR / "yolov8n.pt"

DAMAGE_MODEL_PATH = (
    BASE_DIR
    / "runs"
    / "detect"
    / "runs"
    / "damage_detection"
    / "vehicle_damage_model"
    / "weights"
    / "best.pt"
)


# Load models
vehicle_model = YOLO(str(VEHICLE_MODEL_PATH))
damage_model = YOLO(str(DAMAGE_MODEL_PATH))

print("Vehicle detection model loaded.")
print("Damage detection model loaded.")


def detect_vehicle(image_path):

    results = vehicle_model.predict(
        source=image_path,
        conf=0.25,
        verbose=False
    )

    vehicle_classes = [
        "car",
        "motorcycle",
        "bus",
        "truck",
        "bicycle"
    ]

    detected_vehicles = []

    for result in results:

        for box in result.boxes:

            class_id = int(box.cls[0])
            class_name = vehicle_model.names[class_id]
            confidence = float(box.conf[0])

            if class_name in vehicle_classes:

                detected_vehicles.append({
                    "vehicle_type": class_name,
                    "confidence": round(confidence, 4)
                })

    detected_vehicles.sort(
        key=lambda x: x["confidence"],
        reverse=True
    )

    return {
        "vehicle_detected": len(detected_vehicles) > 0,
        "vehicles": detected_vehicles
    }


def detect_damage(image_path):

    results = damage_model.predict(
        source=image_path,
        conf=0.25,
        verbose=False
    )

    detected_damage = []

    for result in results:

        for box in result.boxes:

            class_id = int(box.cls[0])
            class_name = damage_model.names[class_id]
            confidence = float(box.conf[0])

            detected_damage.append({
                "damage_type": class_name,
                "confidence": round(confidence, 4)
            })

    return detected_damage


def analyze_vehicle_image(image_path):

    vehicle_result = detect_vehicle(image_path)

    damage_result = detect_damage(image_path)

    vehicles = vehicle_result["vehicles"]

    if vehicles:

        primary_vehicle = vehicles[0]

        vehicle_type = primary_vehicle["vehicle_type"]
        vehicle_confidence = primary_vehicle["confidence"]

    else:

        vehicle_type = "unknown"
        vehicle_confidence = 0.0

    return {
        "vehicle_type": {
            "vehicle_type": vehicle_type,
            "confidence": vehicle_confidence,
            "vehicle_detected": vehicle_result["vehicle_detected"]
        },
        "detected_damage": damage_result
    }

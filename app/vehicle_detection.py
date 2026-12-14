
from ultralytics import YOLO

model = YOLO("yolov8n.pt")


def detect_vehicle(image_path):

    results = model(image_path, verbose=False)

    detected_vehicles = []

    vehicle_classes = ["car", "motorcycle", "bus", "truck", "bicycle"]

    for result in results:
        for box in result.boxes:

            class_id = int(box.cls[0])
            class_name = model.names[class_id]

            if class_name in vehicle_classes:

                confidence = float(box.conf[0])

                detected_vehicles.append({
                    "vehicle_type": class_name,
                    "confidence": round(confidence, 2)
                })

    if detected_vehicles:
        return {
            "vehicle_detected": True,
            "vehicles": detected_vehicles
        }

    else:
        return {
            "vehicle_detected": False,
            "vehicles": []
        }

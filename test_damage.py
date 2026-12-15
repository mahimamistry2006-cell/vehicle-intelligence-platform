from ultralytics import YOLO
from pathlib import Path

MODEL_PATH = (
    "runs/detect/runs/damage_detection/"
    "vehicle_damage_model/weights/best.pt"
)

IMAGE_PATH = "test_car.jpg"

model = YOLO(MODEL_PATH)

print("Classes:", model.names)

results = model.predict(
    source=IMAGE_PATH,
    conf=0.15,
    save=True
)

for result in results:

    print("\nDamage Detection Results:")

    if result.boxes is None or len(result.boxes) == 0:
        print("No damage detected")
        continue

    for box in result.boxes:

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        print({
            "damage_type": model.names[class_id],
            "confidence": round(confidence, 4)
        })

print("\nTesting completed!")
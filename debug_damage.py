
from ultralytics import YOLO
from pathlib import Path

model_path = Path(
    "runs/detect/runs/damage_detection/"
    "vehicle_damage_model/weights/best.pt"
)

image_path = "test_images/car_damage.jpg"

model = YOLO(str(model_path))

print("\nModel classes:", model.names)

for confidence in [0.10, 0.05, 0.01]:

    print(f"\nTesting confidence: {confidence}")

    results = model.predict(
        source=image_path,
        conf=confidence,
        imgsz=640,
        verbose=False
    )

    for result in results:

        print("Detections:", len(result.boxes))

        for box in result.boxes:

            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            score = float(box.conf[0])

            print({
                "damage_severity": class_name,
                "confidence": round(score, 4)
            })

print("\nDiagnostic testing completed!")

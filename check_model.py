
from ultralytics import YOLO

model = YOLO(
    "runs/detect/runs/damage_detection/"
    "vehicle_damage_model/weights/best.pt"
)

print("Original classes:", model.names)

# Define verified class mapping
damage_classes = {
    0: "scratch",
    1: "dent",
    2: "shatter",
    3: "dislocation"
}

image_path = "test_images/car_damage.jpg"

results = model.predict(
    source=image_path,
    conf=0.05,
    imgsz=640,
    verbose=False
)

for result in results:

    print("\nDetections:", len(result.boxes))

    for box in result.boxes:

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        print({
            "damage": damage_classes.get(
                class_id, "unknown"
            ),
            "confidence": round(confidence, 4)
        })

print("\nDamage testing completed!")

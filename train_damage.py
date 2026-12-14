from ultralytics import YOLO
from pathlib import Path

DATASET = Path("datasets/damage_yolo/data.yaml")

model = YOLO("yolo11n.pt")

print("\nStarting Vehicle Damage Detection Training...")

results = model.train(
    data=str(DATASET.resolve()),
    epochs=100,
    imgsz=640,
    batch=8,
    patience=20,
    workers=0,
    device=0 if __import__("torch").cuda.is_available() else "cpu",
    project="runs/damage_detection",
    name="vehicle_damage_model",
    pretrained=True,
    optimizer="AdamW",
    lr0=0.001,
    plots=True,
    save=True,
    seed=42
)

print("\nTraining completed!")

best_model = Path(
    "runs/damage_detection/vehicle_damage_model/weights/best.pt"
)

print("Best model:", best_model.resolve())

trained_model = YOLO(str(best_model))

metrics = trained_model.val(
    data=str(DATASET.resolve()),
    imgsz=640
)

print("\n========== VALIDATION RESULTS ==========")
print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)

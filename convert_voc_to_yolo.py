import os
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image

SOURCE = Path(
    "datasets/damage_dataset/archive (2)/stage-2"
)

OUTPUT = Path("datasets/damage_yolo")

CLASSES = [
    "Level-1",
    "Level-2",
    "Level-3",
    "Level-4"
]

TRAIN_RATIO = 0.80
RANDOM_SEED = 42

random.seed(RANDOM_SEED)


for split in ["train", "val"]:
    (OUTPUT / "images" / split).mkdir(
        parents=True, exist_ok=True
    )
    (OUTPUT / "labels" / split).mkdir(
        parents=True, exist_ok=True
    )


annotations = list((SOURCE / "annots").glob("*.xml"))

valid_samples = []
missing_images = []

for xml_file in annotations:

    root = ET.parse(xml_file).getroot()

    filename = root.findtext("filename")

    image_path = SOURCE / "images" / filename

    if not image_path.exists():
        missing_images.append(filename)
        continue

    width = int(root.findtext("size/width"))
    height = int(root.findtext("size/height"))

    if width <= 0 or height <= 0:

        with Image.open(image_path) as img:
            width, height = img.size

        print(
            f"Recovered dimensions for {filename}: "
            f"{width}x{height}"
        )

    yolo_labels = []
    valid = True

    for obj in root.findall("object"):

        class_name = obj.findtext("name")

        if class_name not in CLASSES:
            print("Unknown class:", class_name)
            valid = False
            break

        bbox = obj.find("bndbox")

        xmin = float(bbox.findtext("xmin"))
        ymin = float(bbox.findtext("ymin"))
        xmax = float(bbox.findtext("xmax"))
        ymax = float(bbox.findtext("ymax"))

        if not (
            0 <= xmin < xmax <= width
            and 0 <= ymin < ymax <= height
        ):
            print("Invalid bounding box:", filename)
            valid = False
            break

        # Pascal VOC to YOLO conversion

        x_center = ((xmin + xmax) / 2) / width
        y_center = ((ymin + ymax) / 2) / height

        box_width = (xmax - xmin) / width
        box_height = (ymax - ymin) / height

        class_id = CLASSES.index(class_name)

        yolo_labels.append(
            f"{class_id} {x_center:.6f} "
            f"{y_center:.6f} {box_width:.6f} "
            f"{box_height:.6f}"
        )

    if valid and yolo_labels:
        valid_samples.append(
            (image_path, xml_file.stem, yolo_labels)
        )


random.shuffle(valid_samples)

split_index = int(len(valid_samples) * TRAIN_RATIO)

train_samples = valid_samples[:split_index]
val_samples = valid_samples[split_index:]

# ---------------- SAVE DATASET ----------------

def save_samples(samples, split):

    for image_path, stem, labels in samples:

        destination_image = (
            OUTPUT / "images" / split / image_path.name
        )

        destination_label = (
            OUTPUT / "labels" / split / f"{stem}.txt"
        )

        shutil.copy2(image_path, destination_image)

        destination_label.write_text(
            "\n".join(labels),
            encoding="utf-8"
        )

save_samples(train_samples, "train")
save_samples(val_samples, "val")


yaml_content = f"""path: {OUTPUT.resolve().as_posix()}
train: images/train
val: images/val

nc: {len(CLASSES)}

names:
"""

for index, name in enumerate(CLASSES):
    yaml_content += f"  {index}: {name}\n"

(OUTPUT / "data.yaml").write_text(
    yaml_content,
    encoding="utf-8"
)


print("\n========== YOLO DATASET CREATED ==========")

print("Original XML files:", len(annotations))
print("Valid samples:", len(valid_samples))
print("Training images:", len(train_samples))
print("Validation images:", len(val_samples))
print("Missing images:", len(missing_images))

print("\nClass mapping:")

for index, name in enumerate(CLASSES):
    print(index, "=", name)

print("\nOutput location:", OUTPUT.resolve())
print("\nDataset conversion completed!")


import os
import xml.etree.ElementTree as ET
from collections import Counter

ANNOT_DIR = "datasets/damage_dataset/archive (2)/stage-2/annots"
IMAGE_DIR = "datasets/damage_dataset/archive (2)/stage-2/images"

class_counts = Counter()
missing_images = []
total_annotations = 0

for filename in os.listdir(ANNOT_DIR):
    if not filename.endswith(".xml"):
        continue

    xml_path = os.path.join(ANNOT_DIR, filename)
    root = ET.parse(xml_path).getroot()

    image_name = root.findtext("filename")

    if not os.path.exists(os.path.join(IMAGE_DIR, image_name)):
        missing_images.append(image_name)

    for obj in root.findall("object"):
        class_name = obj.findtext("name")
        class_counts[class_name] += 1
        total_annotations += 1

print("\n========== DATASET REPORT ==========")
print("Total XML files:", len([
    f for f in os.listdir(ANNOT_DIR)
    if f.endswith(".xml")
]))

print("Total objects:", total_annotations)

print("\nDamage classes:")
for name, count in class_counts.items():
    print(f"{name}: {count}")

print("\nMissing images:", len(missing_images))
print(missing_images[:20])

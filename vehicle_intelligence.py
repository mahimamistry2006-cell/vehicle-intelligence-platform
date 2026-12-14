
import json
from pathlib import Path

from ultralytics import YOLO

from vehicle_intent_detector import VehicleIntentDetector
from metadata_processor import VehicleMetadataProcessor


class VehicleIntelligence:

    def __init__(self):

        print("\nInitializing Vehicle Intelligence Platform...")

        damage_model_path = Path(
            "runs/detect/runs/damage_detection/vehicle_damage_model/weights/best.pt"
        )

        if not damage_model_path.exists():
            raise FileNotFoundError(
                f"Damage model not found: {damage_model_path}"
            )

        self.damage_model = YOLO(str(damage_model_path))


        self.intent_detector = VehicleIntentDetector()

        self.metadata_processor = VehicleMetadataProcessor()

        print("\nAll intelligence modules initialized successfully!")

    def detect_damage(self, image_path):

        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        results = self.damage_model.predict(
            source=str(image_path),
            conf=0.10,
            save=True,
            verbose=True
        )

        print("Model classes:", self.damage_model.names)
        
        detected_damage = []

        for result in results:

            for box in result.boxes:

                class_id = int(box.cls[0])

                DAMAGE_CLASSES = {
                0: "scratch",
                1: "dent",
                2: "shatter",
                3: "dislocation"
                }

                class_name = DAMAGE_CLASSES.get(
                    class_id,
                    "unknown"
                )

                confidence = float(box.conf[0])

                detected_damage.append({
                    "damage_type": class_name,
                    "confidence": round(confidence, 4)
                })

        return detected_damage


    def detect_intent(self, customer_message):

        return self.intent_detector.predict(
            customer_message
        )

    def get_metadata(self, make, model):

        return self.metadata_processor.get_vehicle_details(
            make,
            model
        )


    def calculate_priority(self, damage, intent):

        damage_types = [
            item["damage_type"].lower()
            for item in damage
        ]

        customer_intent = intent["customer_intent"]

        if (
            customer_intent == "insurance_claim"
            or intent["needs_review"]
        ):
            return "high"

        if any(
            word in damage_type
            for damage_type in damage_types
            for word in ["shatter", "broken", "dislocation"]
        ):
            return "high"

        if damage_types or customer_intent in [
            "damage_repair",
            "mechanical_issue"
        ]:
            return "medium"

        return "low"

    def process_vehicle(
        self,
        image_path,
        customer_message,
        make,
        model
    ):

        print("\nProcessing Vehicle Intelligence Request...")

        damage = self.detect_damage(image_path)

        intent = self.detect_intent(
            customer_message
        )

        metadata = self.get_metadata(
            make,
            model
        )

        priority = self.calculate_priority(
            damage,
            intent
        )

        service_record = {

            "vehicle_information": metadata,

            "detected_damage": damage,

            "customer_information": {
                "customer_message": customer_message,
                "customer_intent": intent["customer_intent"],
                "intent_confidence": intent["confidence"],
                "needs_review": intent["needs_review"]
            },

            "service_priority": priority,

            "service_record_status": (
                "review_required"
                if intent["needs_review"] or not metadata["found"]
                else "created"
            )
        }

        return service_record


if __name__ == "__main__":

    intelligence = VehicleIntelligence()

    # Replace with an actual vehicle image.
    IMAGE_PATH = "test_images/car_damage.jpg"

    CUSTOMER_MESSAGE = (
        "I want to claim insurance for my damaged car"
    )

    VEHICLE_MAKE = "Honda"

    VEHICLE_MODEL = "Amaze"

    result = intelligence.process_vehicle(
        image_path=IMAGE_PATH,
        customer_message=CUSTOMER_MESSAGE,
        make=VEHICLE_MAKE,
        model=VEHICLE_MODEL
    )

    print("\n========== VEHICLE SERVICE RECORD ==========")

    print(
        json.dumps(
            result,
            indent=4,
            default=str
        )
    )

    print("\n========== PROCESSING COMPLETED ==========")

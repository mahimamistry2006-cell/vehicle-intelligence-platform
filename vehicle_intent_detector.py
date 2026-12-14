
import joblib
import re
from pathlib import Path


class VehicleIntentDetector:

    SUPPORTED_INTENTS = {
        "insurance_claim",
        "damage_repair",
        "service_booking",
        "repair_inquiry",
        "service_status",
        "mechanical_issue",
        "general_inquiry"
    }

    def __init__(
        self,
        model_path="models/vehicle_intent/vehicle_intent_model.pkl",
        confidence_threshold=0.60
    ):

        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Vehicle intent model not found: {self.model_path}\n"
                "Please run train_vehicle_intent.py first."
            )

        self.model = joblib.load(self.model_path)

        if not hasattr(self.model, "predict_proba"):
            raise ValueError(
                "Model must support predict_proba()."
            )

        model_classes = set(self.model.classes_)

        if not model_classes.issubset(self.SUPPORTED_INTENTS):
            raise ValueError(
                "Model contains unsupported intent labels: "
                f"{model_classes - self.SUPPORTED_INTENTS}"
            )

        print("Vehicle Intent Detector initialized successfully.")

    @staticmethod
    def preprocess(message):

        message = message.lower().strip()

        message = re.sub(
            r"[^a-z0-9\s]",
            " ",
            message
        )

        message = re.sub(
            r"\s+",
            " ",
            message
        )

        return message

    def predict(self, customer_message):

        if not isinstance(customer_message, str):
            raise TypeError(
                "Customer message must be a string."
            )

        if not customer_message.strip():
            raise ValueError(
                "Customer message cannot be empty."
            )

        cleaned_message = self.preprocess(
            customer_message
        )

        probabilities = self.model.predict_proba(
            [cleaned_message]
        )[0]

        best_index = probabilities.argmax()

        predicted_intent = str(
            self.model.classes_[best_index]
        )

        confidence = float(
            probabilities[best_index]
        )

        needs_review = (
            confidence < self.confidence_threshold
        )

        intent_scores = {
            str(intent): round(float(score), 4)
            for intent, score in zip(
                self.model.classes_,
                probabilities
            )
        }

        return {
            "customer_message": customer_message,
            "customer_intent": predicted_intent,
            "confidence": round(confidence, 4),
            "needs_review": needs_review,
            "all_intent_scores": intent_scores
        }


if __name__ == "__main__":

    import json

    detector = VehicleIntentDetector()

    test_messages = [

        "I want to claim insurance for my damaged car",

        "My car has a deep scratch on the door",

        "I want to book a car service",

        "How much will repairing my car cost?",

        "When will my vehicle be ready?",

        "My engine is making strange noises",

        "Hello, I need information about your services",

        "Can you help me with my vehicle?"
    ]

    print("\n========== VEHICLE INTENT TESTING ==========")

    for message in test_messages:

        result = detector.predict(message)

        print("\nCustomer Message:", message)

        print(
            json.dumps(
                result,
                indent=4
            )
        )

    print("\n========== TESTING COMPLETED ==========")

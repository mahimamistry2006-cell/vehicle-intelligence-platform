
import joblib
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "intent_classifier"
    / "intent_model.pkl"
)


class IntentDetector:

    def __init__(self):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Intent model not found: {MODEL_PATH}. "
                "Run train_intent.py first."
            )

        self.model = joblib.load(MODEL_PATH)

        print("ML Intent Detector initialized successfully.")

        print(
            "Available intent classes:",
            list(self.model.classes_)
        )

    def predict(self, customer_message):

        if not isinstance(customer_message, str):
            raise TypeError("Message must be a string.")

        if not customer_message.strip():
            raise ValueError("Message cannot be empty.")

        probabilities = self.model.predict_proba(
            [customer_message]
        )[0]

        best_index = probabilities.argmax()

        predicted_intent = str(
            self.model.classes_[best_index]
        )

        confidence = float(probabilities[best_index])

        # Confidence-based review
        needs_review = confidence < 0.60

        return {
            "customer_message": customer_message,
            "customer_intent": predicted_intent,
            "confidence": round(confidence, 4),
            "needs_review": needs_review,
            "prediction_status": (
                "needs_review"
                if needs_review
                else "predicted"
            )
        }


if __name__ == "__main__":

    import json

    detector = IntentDetector()

    messages = [
        "My car has a dent",
        "I want to claim insurance for my car",
        "Please repair my damaged vehicle",
        "I need vehicle servicing",
        "I have a billing problem",
        "I need information about a product"
    ]

    for message in messages:

        result = detector.predict(message)

        print("\n" + json.dumps(result, indent=4))

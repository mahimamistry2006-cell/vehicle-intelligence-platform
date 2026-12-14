
import joblib
from pathlib import Path


class IntentDetector:

    def __init__(self):

        model_path = Path(
            "models/intent_classifier/intent_model.pkl"
        )

        if not model_path.exists():
            raise FileNotFoundError(
                "Trained intent model not found. "
                "Run train_intent.py first."
            )

        self.model = joblib.load(model_path)

        print("ML Intent Detector initialized successfully.")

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

        return {
            "customer_message": customer_message,
            "customer_intent": predicted_intent,
            "confidence": round(confidence, 4),
            "needs_review": confidence < 0.60
        }


if __name__ == "__main__":

    import json

    detector = IntentDetector()

    messages = [
        "My product is not working properly",
        "I want to cancel my order",
        "I want a refund for my purchase",
        "I have a billing problem",
        "I need information about this product"
    ]

    for message in messages:

        result = detector.predict(message)

        print("\n" + json.dumps(result, indent=4))

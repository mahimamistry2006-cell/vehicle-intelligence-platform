
import json
from intent_detector import IntentDetector

detector = IntentDetector()

test_cases = [
    "I want to claim insurance for my damaged car",
    "My car has a deep scratch on the door",
    "I want to book a car service",
    "How much will repairing my car cost?",
    "When will my vehicle be ready?",
    "My engine is making strange noises",
    "Hello, I need some information",
    "I want to know more about your services"
]

for message in test_cases:

    result = detector.predict(message)

    print("\nCustomer Message:", message)

    print(
        json.dumps(
            result,
            indent=4
        )
    )

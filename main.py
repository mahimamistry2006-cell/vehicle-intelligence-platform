
import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from ultralytics import YOLO

from app.vehicle_detection import (
    detect_vehicle,
    vehicle_model
)
from intent_detector import IntentDetector
from metadata_processor import VehicleMetadataProcessor


app = FastAPI(
    title="Vehicle Intelligence Platform",
    description="Multi-Modal AI Vehicle Inspection System",
    version="2.0.0"
)

BASE_DIR = Path(__file__).resolve().parent

DAMAGE_MODEL_PATH = (
    BASE_DIR
    / "runs"
    / "detect"
    / "runs"
    / "damage_detection"
    / "vehicle_damage_model"
    / "weights"
    / "best.pt"
)


intent_detector = None
metadata_processor = None
damage_model = None

initialization_errors = []


@app.on_event("startup")
def load_models():

    global intent_detector
    global metadata_processor
    global damage_model

    print("Initializing AI models...")

    try:
        intent_detector = IntentDetector()
        print("Intent model loaded.")

    except Exception as error:
        initialization_errors.append(
            f"Intent model: {error}"
        )
        print("Intent model error:", error)

    try:
        metadata_processor = VehicleMetadataProcessor()
        print("Metadata processor loaded.")

    except Exception as error:
        initialization_errors.append(
            f"Metadata processor: {error}"
        )
        print("Metadata error:", error)

    try:
        if not DAMAGE_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Damage model not found: {DAMAGE_MODEL_PATH}"
            )

        damage_model = YOLO(str(DAMAGE_MODEL_PATH))
        print("Damage model loaded.")

    except Exception as error:
        initialization_errors.append(
            f"Damage model: {error}"
        )
        print("Damage model error:", error)

    print("Initialization completed.")


@app.get("/")
def home():

    return {
        "message": "Welcome to Vehicle Intelligence Platform",
        "status": "Application is running",
        "version": "2.0.0"
    }


@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "models": {
            "vehicle_detector": vehicle_model is not None,
            "damage_detector": damage_model is not None,
            "intent_detector": intent_detector is not None,
            "metadata_processor": metadata_processor is not None
        },
        "initialization_errors": initialization_errors
    }


def analyze_vehicle(image_path):

    result = detect_vehicle(image_path)

    vehicles = result.get("vehicles", [])

    if not vehicles:

        return {
            "vehicle_detected": False,
            "vehicle_type": "unknown",
            "confidence": 0.0,
            "vehicles": []
        }

    best_vehicle = max(
        vehicles,
        key=lambda item: item["confidence"]
    )

    return {
        "vehicle_detected": True,
        "vehicle_type": best_vehicle["vehicle_type"],
        "confidence": best_vehicle["confidence"],
        "vehicles": vehicles
    }


def analyze_damage(image_path):

    if damage_model is None:
        raise RuntimeError("Damage detection model is unavailable.")

    results = damage_model.predict(
        source=image_path,
        conf=0.25,
        verbose=False
    )

    detected_damage = []

    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            damage_name = damage_model.names[class_id]

            detected_damage.append({
                "damage_type": str(damage_name),
                "confidence": round(confidence, 4)
            })

    return detected_damage


def calculate_priority(intent, damage):

    intent = str(intent).lower()

    high_priority_keywords = [
        "insurance",
        "accident",
        "emergency"
    ]

    if any(
        keyword in intent
        for keyword in high_priority_keywords
    ):
        return "high"

    if any(
        item["damage_type"] in ["shatter", "dislocation"]
        for item in damage
    ):
        return "high"

    if len(damage) >= 2:
        return "high"

    if damage:
        return "medium"

    return "low"


@app.post("/predict")
async def predict_vehicle(

    image: UploadFile = File(...),

    customer_message: str = Form(...),

    make: str = Form(...),

    model: str = Form(...)

):

    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image."
        )

    if not customer_message.strip():
        raise HTTPException(
            status_code=400,
            detail="Customer message cannot be empty."
        )

    if not make.strip() or not model.strip():
        raise HTTPException(
            status_code=400,
            detail="Vehicle make and model are required."
        )

    if damage_model is None or intent_detector is None:
        raise HTTPException(
            status_code=503,
            detail="Required AI models are not available."
        )

    suffix = Path(image.filename or "vehicle.jpg").suffix.lower()

    if suffix not in [".jpg", ".jpeg", ".png"]:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, JPEG and PNG images are supported."
        )

    temp_path = None

    try:

        image_bytes = await image.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty."
            )

        if len(image_bytes) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Image size must be less than 10 MB."
            )

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp_file:

            temp_file.write(image_bytes)
            temp_path = temp_file.name

        vehicle_result = analyze_vehicle(temp_path)
    
        if not vehicle_result["vehicle_detected"]:
            raise HTTPException(
                status_code=422,
                detail="No supported vehicle detected in the uploaded image."
            )
    
        damage_result = analyze_damage(temp_path)

        intent_result = intent_detector.predict(
            customer_message
        )

        if metadata_processor is not None:

            metadata_result = metadata_processor.get_vehicle_details(
                make=make,
                model=model
            )

        else:

            metadata_result = {
                "found": False,
                "message": "Metadata processor unavailable."
            }


        priority = calculate_priority(
            intent_result["customer_intent"],
            damage_result
        )

        service_record = {

            "vehicle_type": {
                "vehicle_type": vehicle_result["vehicle_type"],
                "confidence": vehicle_result["confidence"],
                "vehicle_detected": vehicle_result["vehicle_detected"]
            },

            "detected_damage": damage_result,

            "customer_information": {
                "customer_message": customer_message,
                "customer_intent": intent_result["customer_intent"],
                "intent_confidence": intent_result["confidence"],
                "needs_review": intent_result["needs_review"]
            },

            "vehicle_information": {
                "make": make,
                "model": model,
                "metadata": metadata_result
            },

            "service_priority": priority,

            "service_record_status": "created"
        }

        return {
            "success": True,
            "message": "Vehicle analysis completed successfully.",
            "service_record": service_record
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Vehicle analysis failed: {str(error)}"
        )

    finally:

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

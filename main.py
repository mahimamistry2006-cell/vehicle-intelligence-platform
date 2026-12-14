import os
import shutil
import uuid
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse

from vehicle_intelligence import VehicleIntelligence


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"

UPLOAD_DIR.mkdir(exist_ok=True)

intelligence = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global intelligence

    print("\nStarting Vehicle Intelligence API...")

    intelligence = VehicleIntelligence()

    print("AI system ready!")

    yield

    print("Shutting down Vehicle Intelligence API...")


app = FastAPI(
    title="Vehicle Intelligence Platform",
    description=(
        "Multimodal AI system for vehicle damage detection, "
        "customer intent detection and vehicle metadata."
    ),
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
def home():
    return {
        "message": "Vehicle Intelligence Platform API",
        "status": "running",
        "documentation": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy" if intelligence else "initializing",
        "service": "Vehicle Intelligence Platform"
    }


@app.post("/predict")
async def predict_vehicle(
    image: UploadFile = File(...),
    customer_message: str = Form(...),
    make: str = Form(...),
    model: str = Form(...)
):

    if intelligence is None:
        raise HTTPException(
            status_code=503,
            detail="AI system is not initialized"
        )

    allowed_extensions = {".jpg", ".jpeg", ".png"}

    extension = Path(image.filename or "").suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, JPEG and PNG images are supported"
        )

    image_name = f"{uuid.uuid4().hex}{extension}"
    image_path = UPLOAD_DIR / image_name

    try:

        max_size = 10 * 1024 * 1024
        total_size = 0

        with image_path.open("wb") as buffer:

            while True:

                chunk = await image.read(1024 * 1024)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > max_size:
                    raise HTTPException(
                        status_code=413,
                        detail="Image exceeds 10 MB limit"
                    )

                buffer.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty"
            )

        result = intelligence.process_vehicle(
            image_path=str(image_path),
            customer_message=customer_message,
            make=make,
            model=model
        )

        return JSONResponse(
            content={
                "success": True,
                "service_record": result
            }
        )

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Vehicle processing failed: {str(error)}"
        )

    finally:

        await image.close()

        if image_path.exists():
            image_path.unlink()


if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=False
    )

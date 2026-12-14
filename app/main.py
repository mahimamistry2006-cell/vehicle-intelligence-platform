
from fastapi import FastAPI

app = FastAPI(
    title="Vehicle Intelligence Platform",
    description="AI-based vehicle inspection and service record system",
    version="1.0.0"
)

@app.get("/")
def home():
    return {
        "message": "Welcome to Vehicle Intelligence Platform",
        "status": "Application is running"
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }

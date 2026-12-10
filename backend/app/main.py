
from fastapi import FastAPI

# Create FastAPI application
app = FastAPI(
    title="WorldForge API",
    description="Backend API for WorldForge Simulator",
    version="1.0.0"
)

# Homepage endpoint
@app.get("/")
def home():
    return {
        "message": "Welcome to WorldForge Backend!",
        "status": "Running"
    }

# Backend health check
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "project": "WorldForge",
        "backend": "FastAPI"
    }

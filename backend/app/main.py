
from fastapi import FastAPI
from backend.app.routes.upload import router as upload_router

# Create FastAPI application
app = FastAPI(
    title="WorldForge API",
    description="Backend API for WorldForge Simulator",
    version="1.0.0"
)
app.include_router(upload_router)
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

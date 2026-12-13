
from fastapi import FastAPI
from backend.app.routes.sessions import router as sessions_router
from backend.app.routes.upload import router as upload_router
from backend.app.config import (
    API_TITLE,
    API_DESCRIPTION,
    API_VERSION
)

# Create FastAPI application
app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION
)

# Register API routes
app.include_router(upload_router)
app.include_router(sessions_router)


@app.get("/")
def home():
    return {
        "message": "Welcome to WorldForge Backend!",
        "status": "Running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "project": "WorldForge",
        "backend": "FastAPI"
    }

from backend.app.routes.generation import router as generation_router
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.app.routes.sessions import router as sessions_router
from backend.app.routes.upload import router as upload_router
from backend.app.routes.signaling import router as signaling_router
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
# Allow React frontend to communicate with FastAPI
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(upload_router)
app.include_router(sessions_router)
app.include_router(generation_router)
app.include_router(signaling_router)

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

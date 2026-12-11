
import os
from pathlib import Path

# Project directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# API configuration
API_TITLE = os.getenv("WORLDFORGE_API_TITLE", "WorldForge API")
API_DESCRIPTION = os.getenv(
    "WORLDFORGE_API_DESCRIPTION",
    "Backend API for WorldForge Simulator"
)
API_VERSION = os.getenv("WORLDFORGE_API_VERSION", "1.0.0")

# Image upload configuration
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
MAX_FILE_SIZE = int(
    os.getenv("WORLDFORGE_MAX_FILE_SIZE", 10 * 1024 * 1024)
)

# Ensure upload directory exists
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

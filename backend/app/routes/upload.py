
from fastapi import APIRouter, UploadFile, File, HTTPException
from PIL import Image, UnidentifiedImageError
from uuid import uuid4
from backend.app.config import UPLOAD_DIR, MAX_FILE_SIZE
from io import BytesIO

router = APIRouter(prefix="/api/v1", tags=["Image Upload"])




@router.post("/upload-image")
async def upload_image(file: UploadFile = File(...)):

    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Only JPEG, PNG and WEBP images are allowed."
        )

    contents = await file.read()

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image size must be 10 MB or less."
        )

    try:
        image = Image.open(BytesIO(contents))
        image.verify()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )

    extension = {
        "image/jpeg": ".jpg",
        "image/png": ".png",
        "image/webp": ".webp"
    }[file.content_type]

    image_id = str(uuid4())
    filename = image_id + extension
    file_path = UPLOAD_DIR / filename

    file_path.write_bytes(contents)

    return {
        "message": "Image uploaded successfully",
        "image_id": image_id,
        "filename": filename,
        "size_bytes": len(contents),
        "status": "success"
    }


import json
from pathlib import Path

from fastapi import APIRouter, HTTPException, Form

from backend.app.models.generation import GenerationJob
from backend.app.generation_store import generation_jobs
from backend.app.config import UPLOAD_DIR


router = APIRouter(tags=["Generation"])


@router.post("/api/generation", status_code=202)
async def start_generation(
    prompt: str = Form(""),
    mode: str = Form(""),
    action: str = Form(""),
    style: str = Form(""),
    image_filenames: str = Form("[]")
):
    try:
        filenames = json.loads(image_filenames)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid image filename list.")

    if not isinstance(filenames, list):
        raise HTTPException(status_code=400, detail="Image filenames must be a list.")

    for filename in filenames:
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise HTTPException(status_code=400, detail="Invalid image filename.")

        if not (UPLOAD_DIR / filename).is_file():
            raise HTTPException(status_code=404, detail=f"Uploaded image not found: {filename}")

    job = GenerationJob(
        prompt=prompt,
        mode=mode,
        action=action,
        style=style,
        image_filenames=filenames
    )

    generation_jobs[job.job_id] = job

    return job


@router.get("/api/generation/{job_id}")
def get_generation(job_id: str):
    if job_id not in generation_jobs:
        raise HTTPException(status_code=404, detail="Generation job not found")

    return generation_jobs[job_id]


@router.get("/api/history")
def get_generation_history():
    return {"items": list(generation_jobs.values())}

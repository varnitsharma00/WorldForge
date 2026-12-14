
from datetime import datetime, timezone
from enum import Enum
from uuid import uuid4

from pydantic import BaseModel, Field


class GenerationStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class GenerationJob(BaseModel):
    job_id: str = Field(default_factory=lambda: str(uuid4()))

    prompt: str = ""
    mode: str = ""
    action: str = ""
    style: str = ""

    # Uploaded reference image filenames
    image_filenames: list[str] = Field(default_factory=list)

    status: GenerationStatus = GenerationStatus.QUEUED
    progress: int = 0

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    thumbnail_url: str | None = None
    video_url: str | None = None
    error: str | None = None

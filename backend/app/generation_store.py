
from backend.app.models.generation import (
    GenerationJob,
    GenerationStatus
)

generation_jobs: dict[str, GenerationJob] = {}


def update_generation_job(
    job_id: str,
    status: GenerationStatus,
    progress: int | None = None,
    error: str | None = None,
    thumbnail_url: str | None = None,
    video_url: str | None = None
) -> GenerationJob:

    if job_id not in generation_jobs:
        raise KeyError("Generation job not found.")

    job = generation_jobs[job_id]

    try:
        new_status = GenerationStatus(status)
    except (ValueError, TypeError):
        raise ValueError("Invalid generation status.")

    allowed_transitions = {
        GenerationStatus.QUEUED: {
            GenerationStatus.PROCESSING,
            GenerationStatus.FAILED
        },
        GenerationStatus.PROCESSING: {
            GenerationStatus.PROCESSING,
            GenerationStatus.COMPLETED,
            GenerationStatus.FAILED
        }
    }

    if new_status not in allowed_transitions.get(job.status, set()):
        raise ValueError(
            f"Cannot change status from {job.status.value} "
            f"to {new_status.value}."
        )

    if progress is None:
        progress = job.progress

    if not isinstance(progress, int) or isinstance(progress, bool):
        raise ValueError("Progress must be an integer.")

    if not 0 <= progress <= 100:
        raise ValueError("Progress must be between 0 and 100.")

    if new_status == GenerationStatus.PROCESSING:
        if progress >= 100:
            raise ValueError("Processing progress must be below 100.")

    elif new_status == GenerationStatus.COMPLETED:
        progress = 100

    updated_job = job.model_copy(
        update={
            "status": new_status,
            "progress": progress,
            "error": error,
            "thumbnail_url": (
                thumbnail_url
                if thumbnail_url is not None
                else job.thumbnail_url
            ),
            "video_url": (
                video_url
                if video_url is not None
                else job.video_url
            )
        }
    )

    generation_jobs[job_id] = updated_job

    return updated_job


from datetime import datetime, timezone
from uuid import uuid4
from pydantic import BaseModel, Field


class SimulationSession(BaseModel):

    # Unique ID for every simulation session
    session_id: str = Field(default_factory=lambda: str(uuid4()))

    # Session creation timestamp
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    # Current session status
    status: str = "active"

    # Starting image filename
    image_filename: str | None = None

    # Store user actions
    actions: list[str] = Field(default_factory=list)

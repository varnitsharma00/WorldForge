
from fastapi import APIRouter, status

from backend.app.models.session import SimulationSession
from backend.app.session_store import sessions

router = APIRouter(
    prefix="/api/v1/sessions",
    tags=["Simulation Sessions"]
)


@router.post(
    "",
    response_model=SimulationSession,
    status_code=status.HTTP_201_CREATED
)
def create_session():

    # Create a new simulation session
    session = SimulationSession()

    # Store the session using its unique ID
    sessions[session.session_id] = session

    return session

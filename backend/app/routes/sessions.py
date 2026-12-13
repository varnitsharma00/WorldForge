

from fastapi import APIRouter, status, HTTPException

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
@router.get(
    "/{session_id}",
    response_model=SimulationSession
)
def get_session(session_id: str):

    # Check whether the session exists
    if session_id not in sessions:
        raise HTTPException(
            status_code=404,
            detail="Session not found"
        )

    # Return the requested session
    return sessions[session_id]

@router.delete("/{session_id}")
def delete_session(session_id: str):

    # Check whether the session exists
    if session_id not in sessions:
        raise HTTPException(
            status_code=404,
            detail="Session not found"
        )

    # Delete the session
    del sessions[session_id]

    return {
        "message": "Session deleted successfully",
        "session_id": session_id
    }

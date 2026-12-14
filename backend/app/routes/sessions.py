
from fastapi import APIRouter, status, HTTPException

from backend.app.models.session import SimulationSession
from backend.app.session_store import sessions


router = APIRouter(
    prefix="/api/v1/sessions",
    tags=["Simulation Sessions"]
)


# Get all simulation sessions
@router.get("/")
def get_all_sessions():
    return {
        "total": len(sessions),
        "sessions": list(sessions.values())
    }


# Create a new simulation session
@router.post(
    "",
    response_model=SimulationSession,
    status_code=status.HTTP_201_CREATED
)
def create_session():

    session = SimulationSession()

    sessions[session.session_id] = session

    return session


# Get a session using its ID
@router.get(
    "/{session_id}",
    response_model=SimulationSession
)
def get_session(session_id: str):

    if session_id not in sessions:
        raise HTTPException(
            status_code=404,
            detail="Session not found"
        )

    return sessions[session_id]


# Delete a session using its ID
@router.delete("/{session_id}")
def delete_session(session_id: str):

    if session_id not in sessions:
        raise HTTPException(
            status_code=404,
            detail="Session not found"
        )

    del sessions[session_id]

    return {
        "message": "Session deleted successfully",
        "session_id": session_id
    }

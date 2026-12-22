from fastapi import APIRouter, status, HTTPException

from backend.app.models.session import SimulationSession
from backend.app.session_store import (
    sessions,
    create_session as create_stored_session,
    get_session as get_stored_session,
    delete_session as delete_stored_session,
)

router = APIRouter(
    prefix="/api/v1/sessions",
    tags=["Simulation Sessions"]
)


@router.get("/")
def get_all_sessions():
    return {
        "total": len(sessions),
        "sessions": list(sessions.values())
    }


@router.post(
    "",
    response_model=SimulationSession,
    status_code=status.HTTP_201_CREATED
)
def create_session():
    return create_stored_session()


@router.get(
    "/{session_id}",
    response_model=SimulationSession
)
def get_session(session_id: str):
    session = get_stored_session(session_id)

    if session is None:
        raise HTTPException(
            status_code=404,
            detail="Session not found"
        )

    return session


@router.delete("/{session_id}")
def delete_session(session_id: str):
    if not delete_stored_session(session_id):
        raise HTTPException(
            status_code=404,
            detail="Session not found"
        )

    return {
        "message": "Session deleted successfully",
        "session_id": session_id
    }

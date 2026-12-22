from backend.app.models.session import SimulationSession
from backend.app.models.action import ActionType

# Temporary in-memory storage for simulation sessions
sessions: dict[str, SimulationSession] = {}


def create_session() -> SimulationSession:
    session = SimulationSession()
    sessions[session.session_id] = session
    return session


def get_session(session_id: str) -> SimulationSession | None:
    return sessions.get(session_id)


def delete_session(session_id: str) -> bool:
    return sessions.pop(session_id, None) is not None


def record_action(
    session_id: str,
    action: str
) -> SimulationSession | None:
    session = get_session(session_id)

    if session is None:
        return None

    validated_action = ActionType(action)
    session.actions.append(validated_action.value)

    return session

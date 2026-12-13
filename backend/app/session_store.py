
from backend.app.models.session import SimulationSession

# Temporary in-memory storage for simulation sessions
sessions: dict[str, SimulationSession] = {}

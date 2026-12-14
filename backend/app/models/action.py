from enum import Enum
from pydantic import BaseModel


class ActionType(str, Enum):
    MOVE_FORWARD = "MOVE_FORWARD"
    TURN_LEFT = "TURN_LEFT"
    PICK_OBJECT = "PICK_OBJECT"


class ActionRequest(BaseModel):
    action: ActionType
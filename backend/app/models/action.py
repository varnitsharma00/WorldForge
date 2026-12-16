
from enum import Enum
from pydantic import BaseModel


class ActionType(str, Enum):
    MOVE_FORWARD = "MOVE_FORWARD"
    TURN_LEFT = "TURN_LEFT"
    TURN_RIGHT = "TURN_RIGHT"
    PICK_OBJECT = "PICK_OBJECT"


# Maps backend action types to Member 2's DiT action IDs.
ACTION_TO_ID = {
    ActionType.MOVE_FORWARD: 0,
    ActionType.TURN_LEFT: 1,
    ActionType.TURN_RIGHT: 2,
    ActionType.PICK_OBJECT: 3,
}


class ActionRequest(BaseModel):
    action: ActionType

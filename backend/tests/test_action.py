
import unittest
from pydantic import ValidationError

from backend.app.models.action import (
    ActionType,
    ActionRequest,
    ACTION_TO_ID,
)


class TestActionSchema(unittest.TestCase):

    def test_valid_move_forward(self):
        action = ActionRequest(action="MOVE_FORWARD")
        self.assertEqual(action.action, ActionType.MOVE_FORWARD)

    def test_valid_turn_left(self):
        action = ActionRequest(action="TURN_LEFT")
        self.assertEqual(action.action, ActionType.TURN_LEFT)

    def test_valid_turn_right(self):
        action = ActionRequest(action="TURN_RIGHT")
        self.assertEqual(action.action, ActionType.TURN_RIGHT)

    def test_valid_pick_object(self):
        action = ActionRequest(action="PICK_OBJECT")
        self.assertEqual(action.action, ActionType.PICK_OBJECT)

    def test_invalid_action(self):
        with self.assertRaises(ValidationError):
            ActionRequest(action="JUMP")

    def test_action_to_id_mapping(self):
        self.assertEqual(ACTION_TO_ID[ActionType.MOVE_FORWARD], 0)
        self.assertEqual(ACTION_TO_ID[ActionType.TURN_LEFT], 1)
        self.assertEqual(ACTION_TO_ID[ActionType.TURN_RIGHT], 2)
        self.assertEqual(ACTION_TO_ID[ActionType.PICK_OBJECT], 3)

    def test_all_action_ids_are_unique(self):
        self.assertEqual(len(set(ACTION_TO_ID.values())), 4)


if __name__ == "__main__":
    unittest.main()

import unittest
from pydantic import ValidationError

from backend.app.models.action import ActionType, ActionRequest


class TestActionSchema(unittest.TestCase):

    def test_valid_move_forward(self):
        action = ActionRequest(action="MOVE_FORWARD")
        self.assertEqual(action.action, ActionType.MOVE_FORWARD)

    def test_valid_turn_left(self):
        action = ActionRequest(action="TURN_LEFT")
        self.assertEqual(action.action, ActionType.TURN_LEFT)

    def test_valid_pick_object(self):
        action = ActionRequest(action="PICK_OBJECT")
        self.assertEqual(action.action, ActionType.PICK_OBJECT)

    def test_invalid_action(self):
        with self.assertRaises(ValidationError):
            ActionRequest(action="JUMP")


if __name__ == "__main__":
    unittest.main()
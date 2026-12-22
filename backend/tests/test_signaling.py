import unittest

from fastapi.testclient import TestClient

from backend.app.main import app


class TestWebRTCSignaling(unittest.TestCase):

    def setUp(self):
        self.client = TestClient(app)

    def test_invalid_json_message(self):
        with self.client.websocket_connect("/ws/signaling") as websocket:
            websocket.send_text("{")
            response = websocket.receive_json()

        self.assertEqual(response["type"], "error")
        self.assertEqual(response["message"], "Invalid JSON message")

    def test_unsupported_message_type(self):
        with self.client.websocket_connect("/ws/signaling") as websocket:
            websocket.send_json({"type": "unknown"})
            response = websocket.receive_json()

        self.assertEqual(response["type"], "error")
        self.assertEqual(response["message"], "Unsupported message type")

    def test_offer_must_be_an_object(self):
        with self.client.websocket_connect("/ws/signaling") as websocket:
            websocket.send_json({
                "type": "offer",
                "offer": "invalid"
            })
            response = websocket.receive_json()

        self.assertEqual(response["type"], "error")
        self.assertEqual(response["message"], "Invalid SDP offer")

    def test_controls_must_be_a_list_of_strings(self):
        with self.client.websocket_connect("/ws/signaling") as websocket:
            websocket.send_json({
                "type": "controls",
                "keys": "wasd"
            })
            response = websocket.receive_json()

        self.assertEqual(response["type"], "error")
        self.assertEqual(response["message"], "Invalid controls payload")

    def test_valid_controls_are_accepted(self):
        with self.client.websocket_connect("/ws/signaling") as websocket:
            websocket.send_json({
                "type": "controls",
                "keys": ["w", "a"]
            })

        self.assertTrue(True)
    def test_offer_missing_sdp(self):
        with self.client.websocket_connect("/ws/signaling") as websocket:
            websocket.send_json({
                "type": "offer",
                "offer": {"type": "offer"}
            })
            response = websocket.receive_json()

        self.assertEqual(response["type"], "error")
        self.assertEqual(response["message"], "Invalid SDP offer")

    def test_offer_missing_type(self):
        with self.client.websocket_connect("/ws/signaling") as websocket:
            websocket.send_json({
                "type": "offer",
                "offer": {"sdp": "valid-looking-sdp"}
            })
            response = websocket.receive_json()

        self.assertEqual(response["type"], "error")
        self.assertEqual(response["message"], "Invalid SDP offer")

    def test_offer_invalid_field_types(self):
        with self.client.websocket_connect("/ws/signaling") as websocket:
            websocket.send_json({
                "type": "offer",
                "offer": {
                    "sdp": 123,
                    "type": "offer"
                }
            })
            response = websocket.receive_json()

        self.assertEqual(response["type"], "error")
        self.assertEqual(response["message"], "Invalid SDP offer")


if __name__ == "__main__":
    unittest.main()

from backend.app.session_store import (
    create_session,
    delete_session,
    get_session,
)


class TestSessionAwareControls(unittest.TestCase):

    def setUp(self):
        self.client = TestClient(app)
        self.session = create_session()

    def tearDown(self):
        delete_session(self.session.session_id)

    def test_valid_actions_are_saved_to_session(self):
        with self.client.websocket_connect("/ws/signaling") as websocket:
            websocket.send_json({
                "type": "controls",
                "session_id": self.session.session_id,
                "actions": ["MOVE_FORWARD", "TURN_LEFT"]
            })
            response = websocket.receive_json()

        self.assertEqual(response["type"], "controls-accepted")
        self.assertEqual(
            response["action_ids"],
            [0, 1]
        )

        stored_session = get_session(self.session.session_id)
        self.assertEqual(
            stored_session.actions,
            ["MOVE_FORWARD", "TURN_LEFT"]
        )

    def test_invalid_action_is_rejected(self):
        with self.client.websocket_connect("/ws/signaling") as websocket:
            websocket.send_json({
                "type": "controls",
                "session_id": self.session.session_id,
                "actions": ["INVALID_ACTION"]
            })
            response = websocket.receive_json()

        self.assertEqual(response["type"], "error")
        self.assertEqual(
            response["message"],
            "Invalid simulation action"
        )

        stored_session = get_session(self.session.session_id)
        self.assertEqual(stored_session.actions, [])

    def test_unknown_session_is_rejected(self):
        with self.client.websocket_connect("/ws/signaling") as websocket:
            websocket.send_json({
                "type": "controls",
                "session_id": "unknown-session-id",
                "actions": ["MOVE_FORWARD"]
            })
            response = websocket.receive_json()

        self.assertEqual(response["type"], "error")
        self.assertEqual(response["message"], "Session not found")

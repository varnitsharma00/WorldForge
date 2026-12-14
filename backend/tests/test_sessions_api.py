
import unittest

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.session_store import sessions


class TestSessionAPI(unittest.TestCase):

    def setUp(self):
        self.client = TestClient(app)
        sessions.clear()

    def test_create_session(self):
        response = self.client.post("/api/v1/sessions")

        self.assertEqual(response.status_code, 201)

        data = response.json()

        self.assertIn("session_id", data)
        self.assertEqual(data["status"], "active")
        self.assertEqual(data["actions"], [])

    def test_get_existing_session(self):
        create_response = self.client.post("/api/v1/sessions")
        session_id = create_response.json()["session_id"]

        response = self.client.get(
            f"/api/v1/sessions/{session_id}"
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["session_id"], session_id)

    def test_get_nonexistent_session(self):
        response = self.client.get(
            "/api/v1/sessions/invalid-session-123"
        )

        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            response.json()["detail"],
            "Session not found"
        )

    def test_delete_existing_session(self):
        create_response = self.client.post("/api/v1/sessions")
        session_id = create_response.json()["session_id"]

        response = self.client.delete(
            f"/api/v1/sessions/{session_id}"
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["message"],
            "Session deleted successfully"
        )

        get_response = self.client.get(
            f"/api/v1/sessions/{session_id}"
        )

        self.assertEqual(get_response.status_code, 404)

    def test_delete_nonexistent_session(self):
        response = self.client.delete(
            "/api/v1/sessions/invalid-session-123"
        )

        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            response.json()["detail"],
            "Session not found"
        )

    # Test listing when no sessions exist
    def test_list_empty_sessions(self):
        response = self.client.get("/api/v1/sessions/")

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(data["total"], 0)
        self.assertEqual(data["sessions"], [])

    # Test listing multiple sessions
    def test_list_multiple_sessions(self):
        self.client.post("/api/v1/sessions")
        self.client.post("/api/v1/sessions")

        response = self.client.get("/api/v1/sessions/")

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(data["total"], 2)
        self.assertEqual(len(data["sessions"]), 2)


if __name__ == "__main__":
    unittest.main()

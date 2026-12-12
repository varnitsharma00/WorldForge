
import unittest

from backend.app.models.session import SimulationSession


class TestSimulationSession(unittest.TestCase):

    def test_unique_session_ids(self):
        session1 = SimulationSession()
        session2 = SimulationSession()

        self.assertNotEqual(
            session1.session_id,
            session2.session_id
        )

    def test_default_status(self):
        session = SimulationSession()
        self.assertEqual(session.status, "active")

    def test_independent_action_lists(self):
        session1 = SimulationSession()
        session2 = SimulationSession()

        session1.actions.append("MOVE_FORWARD")

        self.assertEqual(session1.actions, ["MOVE_FORWARD"])
        self.assertEqual(session2.actions, [])

    def test_default_image_filename(self):
        session = SimulationSession()
        self.assertIsNone(session.image_filename)


if __name__ == "__main__":
    unittest.main()

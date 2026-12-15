
import unittest

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.generation_store import generation_jobs


class TestGenerationAPI(unittest.TestCase):

    def setUp(self):
        self.client = TestClient(app)
        generation_jobs.clear()

    def test_create_generation_job(self):
        response = self.client.post(
            "/api/generation",
            data={
                "prompt": "Warehouse simulation",
                "mode": "Image to Video",
                "action": "MOVE_FORWARD",
                "style": "3D World",
                "image_filenames": "[]"
            }
        )

        self.assertEqual(response.status_code, 202)

        data = response.json()

        self.assertIn("job_id", data)
        self.assertEqual(data["prompt"], "Warehouse simulation")
        self.assertEqual(data["status"], "queued")
        self.assertEqual(data["progress"], 0)

    def test_get_existing_generation_job(self):
        create_response = self.client.post(
            "/api/generation",
            data={"image_filenames": "[]"}
        )

        job_id = create_response.json()["job_id"]

        response = self.client.get(
            f"/api/generation/{job_id}"
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["job_id"], job_id)

    def test_get_nonexistent_generation_job(self):
        response = self.client.get(
            "/api/generation/invalid-job-id"
        )

        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            response.json()["detail"],
            "Generation job not found"
        )

    def test_generation_history(self):
        self.client.post(
            "/api/generation",
            data={"image_filenames": "[]"}
        )

        self.client.post(
            "/api/generation",
            data={"image_filenames": "[]"}
        )

        response = self.client.get("/api/history")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json()["items"]), 2)

    def test_invalid_image_filename_json(self):
        response = self.client.post(
            "/api/generation",
            data={"image_filenames": "invalid-json"}
        )

        self.assertEqual(response.status_code, 400)

    def test_image_filenames_must_be_list(self):
        response = self.client.post(
            "/api/generation",
            data={"image_filenames": '"warehouse.jpg"'}
        )

        self.assertEqual(response.status_code, 400)

    def test_invalid_image_filename_path(self):
        response = self.client.post(
            "/api/generation",
            data={"image_filenames": '["../warehouse.jpg"]'}
        )

        self.assertEqual(response.status_code, 400)

    def test_missing_uploaded_image(self):
        response = self.client.post(
            "/api/generation",
            data={"image_filenames": '["missing-image.jpg"]'}
        )

        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()

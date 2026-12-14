import unittest

from backend.app.models.generation import (
    GenerationJob,
    GenerationStatus
)


class TestGenerationJob(unittest.TestCase):

    def test_default_job_creation(self):
        job = GenerationJob()

        self.assertIsNotNone(job.job_id)
        self.assertEqual(job.status, GenerationStatus.QUEUED)
        self.assertEqual(job.progress, 0)

    def test_unique_job_ids(self):
        job1 = GenerationJob()
        job2 = GenerationJob()

        self.assertNotEqual(job1.job_id, job2.job_id)

    def test_custom_job_data(self):
        job = GenerationJob(
            prompt="Warehouse simulation",
            mode="Image to Video",
            action="MOVE_FORWARD",
            style="3D World"
        )

        self.assertEqual(job.prompt, "Warehouse simulation")
        self.assertEqual(job.action, "MOVE_FORWARD")


if __name__ == "__main__":
    unittest.main()
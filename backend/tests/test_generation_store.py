
import unittest

from backend.app.generation_store import (
    generation_jobs,
    update_generation_job
)
from backend.app.models.generation import (
    GenerationJob,
    GenerationStatus
)


class TestGenerationStore(unittest.TestCase):

    def setUp(self):
        generation_jobs.clear()

        self.job = GenerationJob()
        generation_jobs[self.job.job_id] = self.job

    def test_queued_to_processing(self):
        updated = update_generation_job(
            self.job.job_id,
            GenerationStatus.PROCESSING,
            progress=25
        )

        self.assertEqual(updated.status, GenerationStatus.PROCESSING)
        self.assertEqual(updated.progress, 25)

    def test_processing_to_processing(self):
        update_generation_job(
            self.job.job_id,
            GenerationStatus.PROCESSING,
            progress=25
        )

        updated = update_generation_job(
            self.job.job_id,
            GenerationStatus.PROCESSING,
            progress=60
        )

        self.assertEqual(updated.status, GenerationStatus.PROCESSING)
        self.assertEqual(updated.progress, 60)

    def test_processing_to_completed(self):
        update_generation_job(
            self.job.job_id,
            GenerationStatus.PROCESSING,
            progress=50
        )

        updated = update_generation_job(
            self.job.job_id,
            GenerationStatus.COMPLETED
        )

        self.assertEqual(updated.status, GenerationStatus.COMPLETED)
        self.assertEqual(updated.progress, 100)

    def test_queued_to_failed(self):
        updated = update_generation_job(
            self.job.job_id,
            GenerationStatus.FAILED,
            error="Model unavailable"
        )

        self.assertEqual(updated.status, GenerationStatus.FAILED)
        self.assertEqual(updated.error, "Model unavailable")

    def test_processing_to_failed(self):
        update_generation_job(
            self.job.job_id,
            GenerationStatus.PROCESSING,
            progress=40
        )

        updated = update_generation_job(
            self.job.job_id,
            GenerationStatus.FAILED,
            error="Inference failed"
        )

        self.assertEqual(updated.status, GenerationStatus.FAILED)
        self.assertEqual(updated.progress, 40)
        self.assertEqual(updated.error, "Inference failed")

    def test_invalid_transition(self):
        with self.assertRaises(ValueError):
            update_generation_job(
                self.job.job_id,
                GenerationStatus.COMPLETED
            )

    def test_invalid_progress(self):
        with self.assertRaises(ValueError):
            update_generation_job(
                self.job.job_id,
                GenerationStatus.PROCESSING,
                progress=150
            )

    def test_negative_progress(self):
        with self.assertRaises(ValueError):
            update_generation_job(
                self.job.job_id,
                GenerationStatus.PROCESSING,
                progress=-1
            )

    def test_boolean_progress(self):
        with self.assertRaises(ValueError):
            update_generation_job(
                self.job.job_id,
                GenerationStatus.PROCESSING,
                progress=True
            )

    def test_processing_progress_cannot_be_100(self):
        with self.assertRaises(ValueError):
            update_generation_job(
                self.job.job_id,
                GenerationStatus.PROCESSING,
                progress=100
            )

    def test_preserve_existing_output_urls(self):
        update_generation_job(
            self.job.job_id,
            GenerationStatus.PROCESSING,
            progress=30,
            thumbnail_url="thumbnail.png",
            video_url="output.mp4"
        )

        updated = update_generation_job(
            self.job.job_id,
            GenerationStatus.PROCESSING,
            progress=60
        )

        self.assertEqual(updated.thumbnail_url, "thumbnail.png")
        self.assertEqual(updated.video_url, "output.mp4")

    def test_missing_job(self):
        with self.assertRaises(KeyError):
            update_generation_job(
                "unknown-job",
                GenerationStatus.PROCESSING
            )


if __name__ == "__main__":
    unittest.main()

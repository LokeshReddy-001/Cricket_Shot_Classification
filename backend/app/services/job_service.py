import logging
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from typing import Literal
from uuid import UUID

from app.core.config import Settings
from app.ml.model_loader import Models
from app.schemas.jobs import Job, Shot
from app.services import clip_service, ensemble_service, gemini_service

log = logging.getLogger(__name__)


class JobService:
    """Serialize GPU work and persist atomic job snapshots for polling and deep links."""

    def __init__(self, settings: Settings, models: Models):
        self.state_lock = Lock()
        self.settings = settings
        self.models = models
        self.uploads = settings.storage / "uploads"
        self.clips = settings.storage / "clips"
        self.jobs = settings.storage / "jobs"
        for folder in (self.uploads, self.clips, self.jobs):
            folder.mkdir(exist_ok=True, parents=True)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="crease")
        for path in self.jobs.glob("*.json"):
            job = Job.model_validate_json(path.read_text(encoding="utf-8"))
            if job.status not in {"completed", "failed"}:
                job.status = "failed"
                job.error = "Processing was interrupted. Upload the video again to retry."
                shutil.rmtree(self.clips / str(job.job_id), ignore_errors=True)
                self.save(job)
        # All original uploads are temporary. Only remove files owned by this service.
        for path in self.uploads.iterdir():
            try:
                UUID(path.name.split(".")[0])
            except ValueError:
                continue
            if path.is_file():
                path.unlink(missing_ok=True)

    def save(self, job: Job) -> None:
        path = self.jobs / f"{job.job_id}.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(job.model_dump_json(), encoding="utf-8")
        with self.state_lock:
            temp.replace(path)

    def get(self, job_id: UUID) -> Job:
        with self.state_lock:
            return Job.model_validate_json((self.jobs / f"{job_id}.json").read_text(encoding="utf-8"))

    def submit(self, job: Job, source: Path) -> None:
        self.save(job)
        self.pool.submit(self.run, job, source)

    def run(self, job: Job, source: Path) -> None:
        """Probe, detect, clip and classify a single job away from the web event loop."""
        settings = self.settings
        folder = self.clips / str(job.job_id)
        converted = self.uploads / f"{job.job_id}.detector.mp4"

        def stage(status: Literal["detecting_shots", "clipping", "predicting", "completed", "failed"], progress: int) -> None:
            if job.status != status:
                log.info("Job %s entered %s", job.job_id, status)
            job.status, job.progress = status, progress
            self.save(job)

        try:
            stage("detecting_shots", 5)
            duration = clip_service.duration_seconds(source, settings.ffprobe)
            detection_video = source
            if source.suffix == ".mkv":
                clip_service.cut_clip(source, 0, duration, converted, settings.ffmpeg)
                detection_video = converted
            detections = gemini_service.detect(detection_video, settings)
            ranges, job.note = gemini_service.shot_ranges(detections, duration, settings.padding)
            folder.mkdir()
            stage("clipping", 25)
            clips = []
            for index, (start, end) in enumerate(ranges, 1):
                clip = folder / f"shot_{index:03}.mp4"
                clip_service.cut_clip(source, start, end, clip, settings.ffmpeg)
                clips.append(clip)
                stage("clipping", 25 + 25 * index // len(ranges))
            stage("predicting", 50)
            shots = []
            for index, (clip, (start, end)) in enumerate(zip(clips, ranges), 1):
                if job.model == "v4":
                    if self.models.v4 is None:
                        raise RuntimeError("v4 model weights are not loaded.")
                    predictions = self.models.v4.predict(clip)
                else:
                    if not self.models.ensemble_ready:
                        raise RuntimeError("Ensemble checkpoints are not loaded (run 'git lfs pull' to download them).")
                    predictions = ensemble_service.predict(clip, self.models, settings)
                shots.append(Shot(shot_id=index, start_time=start, end_time=end,
                                  clip_url=f"/api/clips/{job.job_id}/{clip.name}", top_predictions=predictions))
                stage("predicting", 50 + 49 * index // len(clips))
            job.frames = [self.models.v4.seq_len] if job.model == "v4" else [settings.legacy_frames, settings.new_frames, settings.new_frames]
            job.results = shots
            stage("completed", 100)
        except Exception as exc:
            log.exception("Job %s failed during %s", job.job_id, job.status)
            shutil.rmtree(folder, ignore_errors=True)
            job.error = str(exc) if isinstance(exc, (ValueError, RuntimeError)) else "Processing failed. Try uploading the video again."
            stage("failed", job.progress)
        finally:
            source.unlink(missing_ok=True)
            converted.unlink(missing_ok=True)

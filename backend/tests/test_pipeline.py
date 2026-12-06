"""Offline integration coverage for the three supplied weights and the multi-shot API."""
import json
import logging
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from uuid import uuid4

import torch
from fastapi.testclient import TestClient
from google.genai import types

from app.core.config import Settings
from app.main import create_app
from app.schemas.jobs import Timestamp
from app.services import gemini_service


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        logging.getLogger("httpx").setLevel(logging.WARNING)
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.settings = Settings.from_env().model_copy(update={"storage": cls.root / "storage", "max_upload_mb": 1})
        cls.video = cls.root / "fixture.mp4"
        subprocess.run([cls.settings.ffmpeg, "-v", "error", "-f", "lavfi", "-i", "testsrc=size=160x90:rate=25",
                        "-f", "lavfi", "-i", "sine=frequency=440", "-t", "4", "-pix_fmt", "yuv420p",
                        "-c:v", "libx264", "-c:a", "aac", str(cls.video)], check=True)
        torch.set_num_threads(2)
        cls.client = TestClient(create_app(cls.settings))
        cls.client.__enter__()
        cls.addClassCleanup(cls.client.__exit__, None, None, None)

    def submit(self, name, data, model=None):
        form = {"model": model} if model is not None else {}
        return self.client.post("/api/analyze", files={"video": (name, data, "video/mp4")}, data=form)

    def wait(self, response):
        self.assertEqual(response.status_code, 202, response.text)
        job_id = response.json()["job_id"]
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            status = self.client.get(f"/api/jobs/{job_id}")
            self.assertEqual(status.status_code, 200)
            job = status.json()
            if job["status"] in {"completed", "failed"}:
                return job
            time.sleep(0.1)
        self.fail("Timed out waiting for analysis")

    def test_multi_shot_pipeline(self):
        if not self.client.app.state.service.models.ensemble_ready:
            self.skipTest("Git LFS ensemble checkpoints are not pulled.")
        events = [Timestamp(shot_number=3, start_time=4.0, end_time=5.0),
                  Timestamp(shot_number=2, start_time=2.9, end_time=3.9),
                  Timestamp(shot_number=1, start_time=0.1, end_time=1.2)]
        with patch.object(gemini_service, "detect", return_value=events):
            job = self.wait(self.submit("video.mp4", self.video.read_bytes()))
        self.assertEqual(job["status"], "completed", job["error"])
        self.assertEqual(job["progress"], 100)
        self.assertEqual(job["frames"], [20, 30, 30])
        self.assertEqual([(s["start_time"], s["end_time"]) for s in job["results"]], [(0, 1.7), (2.4, 4)])
        for shot in job["results"]:
            picks = shot["top_predictions"]
            self.assertEqual(len({p["label"] for p in picks}), 3)
            self.assertEqual(picks, sorted(picks, key=lambda p: p["confidence"], reverse=True))
            response = self.client.get(shot["clip_url"], headers={"Range": "bytes=0-63"})
            self.assertEqual(response.status_code, 206)
            self.assertEqual(len(response.content), 64)
            path = self.settings.storage / "clips" / job["job_id"] / shot["clip_url"].split("/")[-1]
            streams = subprocess.check_output([self.settings.ffprobe, "-v", "error", "-show_entries",
                                               "stream=codec_name", "-of", "json", str(path)])
            self.assertEqual({s["codec_name"] for s in json.loads(streams)["streams"]}, {"aac", "h264"})
        self.assertFalse(list((self.settings.storage / "uploads").glob(job["job_id"] + ".*")))

    def test_out_of_bounds_clips(self):
        outside = [
            Timestamp(shot_number=1, start_time=-0.1, end_time=0.5),
            Timestamp(shot_number=2, start_time=3.8, end_time=4.1),
        ]
        valid = Timestamp(shot_number=3, start_time=2.5, end_time=4.0)
        self.assertEqual(gemini_service.shot_ranges([*outside, valid], 4, 0.5)[0], [(2, 4)])
        self.assertEqual(gemini_service.shot_ranges(outside[:1], 4, 0.5)[0], [])
        model_choice = "ensemble" if self.client.app.state.service.models.ensemble_ready else "v4"
        with patch.object(gemini_service, "detect", return_value=outside):
            job = self.wait(self.submit("video.mp4", self.video.read_bytes(), model=model_choice))
        self.assertEqual(job["status"], "completed", job["error"])
        self.assertEqual(job["results"], [])
        self.assertIn("skipped", job["note"])

    def test_fallback_and_failure(self):
        one = Timestamp(shot_number=1, start_time=1.0, end_time=2.0)
        for data in ([], [one]):
            self.assertEqual(gemini_service.shot_ranges(data, 4, 0.5)[0], [(0, 4)])
        model_choice = "ensemble" if self.client.app.state.service.models.ensemble_ready else "v4"
        with patch.object(gemini_service, "detect", return_value=[]):
            job = self.wait(self.submit("video.mp4", self.video.read_bytes(), model=model_choice))
        self.assertEqual(job["status"], "completed", job["error"])
        self.assertEqual(len(job["results"]), 1)
        self.assertIn("No shots detected", job["note"])
        with patch.object(gemini_service, "detect", side_effect=RuntimeError("Gemini unavailable")):
            failed = self.wait(self.submit("video.mp4", self.video.read_bytes(), model=model_choice))
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["error"], "Gemini unavailable")

    def test_upload_validation_and_beta(self):
        model_choice = "ensemble" if self.client.app.state.service.models.ensemble_ready else "v4"
        self.assertEqual(self.submit("bat.exe", b"x", model=model_choice).status_code, 415)
        self.assertEqual(self.submit("empty.mp4", b"", model=model_choice).status_code, 400)
        self.assertEqual(self.submit("large.mp4", bytes(1048577), model=model_choice).status_code, 413)
        self.assertEqual(self.wait(self.submit("broken.mp4", b"invalid", model=model_choice))["status"], "failed")
        self.assertEqual(self.client.get(f"/api/jobs/{uuid4()}").status_code, 404)
        if not self.client.app.state.service.models.ensemble_ready:
            self.skipTest("Git LFS legacy checkpoint is not pulled.")
        result = self.client.post("/api/predict", files={"video": ("clip.mp4", self.video.read_bytes())})
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["frames_analyzed"], 20)
        self.assertLessEqual(result.json()["confidence"], 1)

    def test_weighted_ensemble_matches_supplied_inference(self):
        if not self.client.app.state.service.models.ensemble_ready:
            self.skipTest("Git LFS ensemble checkpoints are not pulled.")
        from app.ml.model_10k import CLASSES, sample_video
        from app.ml.model_10_shared import predict_video
        from app.services.ensemble_service import predict

        models = self.client.app.state.service.models
        settings = self.settings.model_copy(update={"weights": (1.0, 2.0, 3.0)})
        with torch.inference_mode():
            legacy_probs = models.legacy(sample_video(str(self.video)).to(models.device)).softmax(-1)[0].tolist()
            sources = [dict(zip(CLASSES, legacy_probs))]
            for model in models.newer:
                sources.append(predict_video(self.video, model=model, device=models.device)["probabilities"])
        scores = {label: 100 * sum(w * p[label] for w, p in zip(settings.weights, sources)) / sum(settings.weights)
                  for label in CLASSES}
        expected = sorted(scores, key=scores.get, reverse=True)[:3]
        actual = predict(self.video, models, settings)
        self.assertEqual([p.label for p in actual], expected)
        for pick in actual:
            self.assertAlmostEqual(pick.confidence, scores[pick.label], delta=0.006)

    def test_gemini_file_lifecycle(self):
        from pydantic import SecretStr
        settings = self.settings.model_copy(update={"gemini_key": SecretStr("test-only")})
        client = MagicMock()
        uploaded = types.File(name="files/test", state="PROCESSING", mime_type="video/mp4", uri="https://example.org/file")
        client.files.upload.return_value = uploaded
        client.files.get.return_value = uploaded.model_copy(update={"state": types.FileState.ACTIVE})
        client.models.generate_content.return_value.text = '[{"shot_number":1,"start_time":0.2,"end_time":1.2}]'
        with patch.object(gemini_service.genai, "Client") as factory, patch.object(gemini_service.time, "sleep"):
            factory.return_value.__enter__.return_value = client
            self.assertEqual(gemini_service.detect(self.video, settings)[0].end_time, 1.2)
            client.files.delete.assert_called_once_with(name="files/test")
            client.models.generate_content.return_value.text = "{}"
            with self.assertRaisesRegex(ValueError, "timestamps"):
                gemini_service.detect(self.video, settings)
            self.assertEqual(client.files.delete.call_count, 2)

    def test_v4_health_and_multi_shot_pipeline(self):
        from app.ml.model_v4 import CLASSES as V4_CLASSES

        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        payload = health.json()
        self.assertTrue(payload["model_loaded"])
        self.assertEqual(payload["v4_frames"], 20)
        self.assertEqual(payload["v4_classes"], V4_CLASSES)
        models_by_id = {m["id"]: m for m in payload["available_models"]}
        self.assertTrue(models_by_id["v4"]["ready"])

        events = [
            Timestamp(shot_number=2, start_time=2.9, end_time=3.9),
            Timestamp(shot_number=1, start_time=0.1, end_time=1.2),
        ]
        with patch.object(gemini_service, "detect", return_value=events):
            job = self.wait(self.submit("video.mp4", self.video.read_bytes(), model="v4"))
        self.assertEqual(job["status"], "completed", job["error"])
        self.assertEqual(job["model"], "v4")
        self.assertEqual(job["frames"], [20])
        self.assertEqual([(s["start_time"], s["end_time"]) for s in job["results"]], [(0, 1.7), (2.4, 4)])
        for shot in job["results"]:
            picks = shot["top_predictions"]
            self.assertEqual(len(picks), 3)
            self.assertTrue(all(p["label"] in V4_CLASSES for p in picks))
            self.assertEqual(picks, sorted(picks, key=lambda p: p["confidence"], reverse=True))

    def test_v4_cropping_padding_and_fallback(self):
        from app.ml.model_v4 import CLASSES as V4_CLASSES, expand_and_clamp_box, select_best_box

        self.assertEqual(expand_and_clamp_box((20.0, 10.0, 60.0, 50.0), 160, 90, 0.15), (14, 4, 66, 56))
        self.assertEqual(expand_and_clamp_box((1.0, 1.0, 159.0, 89.0), 160, 90, 0.15), (0, 0, 160, 90))

        empty_res = MagicMock()
        empty_res.boxes = []
        self.assertIsNone(select_best_box(empty_res))

        multi_res = MagicMock()
        multi_res.boxes = MagicMock()
        multi_res.boxes.__len__.return_value = 2
        multi_res.boxes.conf = torch.tensor([0.3, 0.85])
        multi_res.boxes.xyxy = torch.tensor([[0.0, 0.0, 10.0, 10.0], [30.0, 15.0, 90.0, 75.0]])
        self.assertEqual(select_best_box(multi_res), (30.0, 15.0, 90.0, 75.0))

        v4 = self.client.app.state.service.models.v4
        self.assertIsNotNone(v4)
        fake_results = [empty_res, multi_res] + [empty_res] * (v4.seq_len - 2)
        with patch.object(v4.detector, "predict", return_value=fake_results) as mock_predict:
            tensor = v4.preprocess_video(self.video)
            mock_predict.assert_called_once()
        self.assertEqual(tuple(tensor.shape), (1, 20, 3, 160, 160))

        report = v4.predict_video(self.video)
        self.assertIn(report["predicted_shot"], V4_CLASSES)
        self.assertEqual(len(report["probabilities"]), len(V4_CLASSES))
        self.assertEqual(len(report["attention_weights"]), 20)

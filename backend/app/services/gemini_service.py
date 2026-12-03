import logging
import time
from pathlib import Path

from google import genai
from google.genai import errors, types
from pydantic import TypeAdapter, ValidationError

from app.core.config import Settings, VIDEO_TYPES
from app.schemas.jobs import Timestamp

log = logging.getLogger(__name__)
timestamps = TypeAdapter(list[Timestamp])
PROMPT = """Identify every distinct live delivery where the striker plays a batting stroke.
Count each delivery once. Exclude replays, practice swings and repeated angles.
Return ONLY a JSON array in chronological order. Give each delivery a consecutive
shot_number starting at 1. Give numeric start_time and end_time in seconds from the
start of the video, covering preparation through follow-through. Return [] for no shots."""


def detect(video: Path, settings: Settings) -> list[Timestamp]:
    """Upload with the Files API, wait for processing and validate the structured reply."""
    if not settings.gemini_key.get_secret_value():
        raise ValueError("Add GEMINI_API_KEY to backend/.env and restart Crease.")
    with genai.Client(api_key=settings.gemini_key.get_secret_value(),
                      http_options=types.HttpOptions(timeout=300_000)) as client:
        stage = "video upload"
        remote = None
        try:
            remote = client.files.upload(file=video, config={"mime_type": VIDEO_TYPES[video.suffix.lower()]})
            stage = "file processing"
            deadline = time.monotonic() + 900
            while remote.state == types.FileState.PROCESSING and time.monotonic() < deadline:
                time.sleep(2)
                remote = client.files.get(name=remote.name)
            if remote.state != types.FileState.ACTIVE:
                raise ValueError("Gemini could not finish processing this video. Please retry.")
            part = types.Part(file_data=types.FileData(file_uri=remote.uri, mime_type=remote.mime_type),
                              video_metadata=types.VideoMetadata(fps=4))
            stage = "shot detection"
            reply = client.models.generate_content(
                model=settings.gemini_model, contents=[part, PROMPT],
                config=types.GenerateContentConfig(response_mime_type="application/json",
                                                   response_json_schema=timestamps.json_schema()),
            )
            try:
                return timestamps.validate_json(reply.text or "")
            except ValidationError as exc:
                raise ValueError("Gemini returned unreadable shot timestamps. Please retry.") from exc
        except ValueError:
            raise
        except errors.APIError as exc:
            advice = {
                400: "The provider rejected the request.",
                401: "Check the configured API key.",
                403: "Check project permissions for this operation.",
                404: "The requested model or uploaded file was unavailable.",
                429: "The project reached a Gemini rate or quota limit. Check project usage before retrying.",
                503: "Gemini was temporarily unavailable. Try again later.",
            }.get(exc.code, "Retry or check the Gemini service status.")
            raise RuntimeError(f"Gemini {stage} failed (HTTP {exc.code}). {advice}") from None
        except Exception as exc:
            log.warning("Gemini %s failed (%s)", stage, type(exc).__name__)
            raise RuntimeError(f"Gemini {stage} failed ({type(exc).__name__}). Please retry.") from None
        finally:
            if remote and remote.name:
                try:
                    client.files.delete(name=remote.name)
                except Exception:
                    log.warning("Could not remove the temporary Gemini file %s", remote.name)


def shot_ranges(shots: list[Timestamp], duration: float, padding: float) -> tuple[list[tuple[float, float]], str | None]:
    """Skip out-of-bounds detections before padding the remaining clips."""
    if not shots:
        return [(0.0, duration)], "No shots detected. Showing the whole video as Shot 1."

    valid = [s for s in shots if 0 <= s.start_time < s.end_time <= duration]
    if not valid:
        return [], "All detected shots had timestamps outside the video and were skipped."
    if len(shots) == 1:
        return [(0.0, duration)], None

    if len({s.shot_number for s in valid}) != len(valid) or len({(s.start_time, s.end_time) for s in valid}) != len(valid):
        raise ValueError("Gemini returned duplicate shots. Please retry.")
    ordered = sorted(valid, key=lambda shot: shot.start_time)
    note = "Shots with timestamps outside the video were skipped." if len(valid) < len(shots) else None
    return [(max(0.0, s.start_time - padding), min(duration, s.end_time + padding)) for s in ordered], note

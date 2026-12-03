import json
import math
import subprocess
from pathlib import Path


def duration_seconds(video: Path, ffprobe: str = "ffprobe") -> float:
    """Inspect the video stream before sending the upload to Gemini."""
    try:
        raw = subprocess.check_output([
            ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=codec_type:format=duration,format_name", "-of", "json", str(video),
        ], stderr=subprocess.PIPE, text=True)
        info = json.loads(raw)
        duration = float(info["format"]["duration"])
        formats = set(info["format"]["format_name"].split(","))
        allowed = {".mp4": "mp4", ".mov": "mov", ".avi": "avi", ".mkv": "matroska", ".webm": "webm"}
        if (not info.get("streams") or not math.isfinite(duration) or duration <= 0
                or allowed.get(video.suffix.lower()) not in formats):
            raise ValueError
        return duration
    except FileNotFoundError as exc:
        raise RuntimeError("Install ffprobe or set FFPROBE_BIN in backend/.env.") from exc
    except (subprocess.CalledProcessError, ValueError, KeyError, TypeError) as exc:
        raise ValueError("This file has no readable video in the selected format. Try another clip.") from exc


def cut_clip(video: Path, start: float, end: float, output: Path, ffmpeg: str = "ffmpeg") -> None:
    """Use the supplied splitter's seek, stream mapping, H.264/AAC and fast-start settings."""
    try:
        subprocess.run([
            ffmpeg, "-nostdin", "-v", "error", "-ss", str(start), "-i", str(video),
            "-t", str(end - start), "-map", "0:v:0", "-map", "0:a:0?",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
            "-c:v", "libx264", "-c:a", "aac", "-movflags", "+faststart", str(output),
        ], check=True, stderr=subprocess.PIPE)
    except FileNotFoundError as exc:
        raise RuntimeError("Install ffmpeg or set FFMPEG_BIN in backend/.env.") from exc
    except subprocess.CalledProcessError as exc:
        raise ValueError("FFmpeg could not export this clip. Try another video.") from exc

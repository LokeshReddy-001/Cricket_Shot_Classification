"""Split a short MP4 into cricket strokes. Requires requests, ffmpeg, ffprobe and GEMINI_API_KEY."""
import argparse
import base64
import json
import os
from pathlib import Path
import shutil
import tempfile

import requests

from backend.app.services.clip_service import cut_clip, duration_seconds

MODEL = "gemini-3.5-flash-lite"
PROMPT = (
    "Identify each distinct live cricket delivery where the striker plays a batting stroke. "
    "Count each delivery once, exclude replays, practice swings and follow-throughs. "
    "Give approximate stroke time in seconds from video start, short visual evidence and uncertainty. "
    "Return a JSON array with seconds, observation, uncertain for each shot in order."
)


def _api_key():
    key = os.environ.get("GEMINI_API_KEY")
    if not key and os.name == "nt":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as env:
                key = winreg.QueryValueEx(env, "GEMINI_API_KEY")[0]
        except FileNotFoundError:
            pass
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY in the backend environment.")
    return key


def _detect(video):
    data = base64.b64encode(video.read_bytes()).decode("ascii")
    parts = [
        {"inlineData": {"mimeType": "video/mp4", "data": data}, "videoMetadata": {"fps": 4}},
        {"text": PROMPT},
    ]
    response = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
        headers={"x-goog-api-key": _api_key()},
        json={"contents": [{"parts": parts}], "generationConfig": {"responseMimeType": "application/json"}},
        timeout=180,
    )
    response.raise_for_status()
    result = response.json()
    parts = result["candidates"][0]["content"]["parts"]
    shots = json.loads("".join(p.get("text", "") for p in parts if not p.get("thought")))
    if not isinstance(shots, list):
        raise ValueError("Expected a JSON array of stroke predictions from Gemini.")
    return shots


def split_video(video_path, output_dir):
    """Send one MP4 to Gemini and export clips. Return a JSON-serializable manifest.

    Each successful invocation creates a separate directory inside output_dir.
    Clip paths are relative to the directory named in the manifest.
    """
    video = Path(video_path).resolve(strict=True)
    if video.suffix.lower() != ".mp4":
        raise ValueError("Expected an MP4 video.")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("Install ffmpeg and ffprobe and add them to PATH.")
    duration = duration_seconds(video)

    shots = _detect(video)
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="shots_", dir=root))
    clips, skipped, valid = [], [], {}
    try:
        for shot in shots:
            seconds = shot.get("seconds") if isinstance(shot, dict) else None
            if type(seconds) not in (float, int) or not 0 <= seconds < duration:
                skipped.append({"reason": "invalid timestamp", "prediction": shot})
            elif seconds in valid:
                skipped.append({"reason": "duplicate timestamp", "prediction": shot})
            else:
                valid[seconds] = shot
        for index, seconds in enumerate(sorted(valid), 1):
            start = max(0, seconds - 1)
            end = min(duration, seconds + 1)
            filename = f"shot_{index:03}.mp4"
            cut_clip(video, start, end, folder / filename)
            clips.append({"file": filename, "seconds": seconds, "start": start, "end": end,
                          "observation": valid[seconds].get("observation"),
                          "uncertain": valid[seconds].get("uncertain")})
        result = {"directory": str(folder), "model": MODEL, "duration": duration,
                  "clips": clips, "skipped": skipped}
        (folder / "manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
    except BaseException:
        shutil.rmtree(folder)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", help="Input MP4")
    parser.add_argument("--output", default="shot_exports", help="Parent directory for clip exports")
    args = parser.parse_args()
    print(json.dumps(split_video(args.video, args.output), indent=2))

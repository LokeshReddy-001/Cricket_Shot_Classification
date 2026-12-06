# Cricket Shot Classification (CreaseX)

Upload a cricket highlight video to find the batting shots it contains. CreaseX returns a playable clip for each shot, its time range in the original video, and the three most likely labels from a ten-class classifier.

## Architecture

```mermaid
flowchart TD
    UI[React upload and results pages] -->|Upload video| API[FastAPI]
    API -->|Queue job| W[Single background worker]
    W -->|Send video| G[Gemini shot detection]
    G -->|Return time ranges| W
    W --> F[FFmpeg exports one MP4 per shot]
    F --> E[Four local PyTorch classifiers]
    E -->|Rank shot labels| S[Local clip files and JSON job records]
    F -->|Save clips| S
    UI -->|Poll status and request clips| API
    API -->|Read job records and serve clips| S
```

Gemini locates strokes in the full video. The local classifiers label each exported clip. Each classifier uses EfficientNet-B0 to extract frame features, channel attention to weight those features, a bidirectional GRU to capture motion across frames, and temporal attention to pool the sequence. The ensemble averages the four models’ class probabilities and returns the highest three.

## Fresh installation

Install Git LFS before cloning so Git downloads the three trained checkpoints (about 300 MB total).

```powershell
git lfs install
git clone https://github.com/LokeshReddy-001/Cricket_Shot_Classification.git
cd Cricket_Shot_Classification
git lfs pull
```

Use Python 3.11, Node.js 22.12+ or 24, and FFmpeg with `ffmpeg` and `ffprobe` on PATH. On Windows, `winget install --id Gyan.FFmpeg -e` installs the tools. Reopen the terminal and run `ffmpeg -version` and `ffprobe -version`. Alternatively, set the executable paths in the backend environment file.

From the project root in PowerShell:

```powershell
cd backend
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchvision==0.29.1
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
cd ../frontend
npm.cmd ci
```

Set `GEMINI_API_KEY` in `backend/.env` for live detection. On Windows, double-click **Start Backend.cmd** in the repository root. On macOS or Linux, run `.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8001` from `backend/`. Once the backend reports `Application startup complete`, run `npm run dev` in a separate terminal from `frontend/`. Open the upload page, choose a highlight video, and select **Predict**. [Local upload page](http://127.0.0.1:5174)

The explicit CPU wheel pair is the one verified on this machine. For a CUDA installation, install a matching torch/torchvision pair for your driver before installing the other requirements. Crease selects CUDA when available. On macOS or Linux, use `python3.11 -m venv .venv`, `.venv/bin/python`, and `npm`. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

## Project files

| Location | Contents |
| --- | --- |
| `frontend/src/main.jsx` | React Router entry point for home, analyze, results, detail and unknown routes |
| `frontend/src/pages/` | Upload workspace, progress, results grid, shot detail and error states |
| `frontend/src/components/` | Beta branding and layout, preview and drag/drop, shot cards, confidence bars and loading indicator |
| `frontend/src/assets/` | Original beta stylesheet and Tailwind utilities for the new views |
| `frontend/src/hooks/useJobPolling.js`, `frontend/src/services/api.js` | Job polling, request cancellation and API calls |
| `backend/app/main.py`, `backend/app/api/routes/` | FastAPI startup, CORS, uploads, readout, job lookup and health |
| `backend/app/core/config.py`, `backend/app/schemas/jobs.py` | Environment configuration, timestamp validation and response models |
| `backend/app/services/` | Gemini upload and detection, FFmpeg export, ensemble inference and job storage |
| `backend/app/ml/` | Startup loaders, beta sampler and model, and the newer shared inference implementation |
| `backend/tests/test_pipeline.py` | Offline integration tests using synthetic video and the supplied weights |
| `backend/storage/` | Temporary uploads, persistent job JSON and completed clips |
| `training/` | Supplied training notebook |
| `shot_splitter.py` | Original standalone splitter CLI, sharing its FFmpeg functions with the backend |

## Model inputs and ensemble

| Model | Supplied checkpoint | Default frames |
| --- | --- | --- |
| A | `backend/app/ml/Models/Model 10k.ckpt` | 20 |
| B | `backend/app/ml/Models/Model 10 - 1.ckpt` | 30 |
| C | `backend/app/ml/Models/Model 10 - 2.ckpt` | 30 |
| D | `backend/app/ml/Models/v4_classifier_weights.pt` | 20 |

The three renamed files retain the original PyTorch checkpoint contents. The checkpoint hyperparameters confirm 10 outputs and frame counts of 20, 30 and 30. The class order comes from the legacy and shared inference scripts. The checkpoints do not embed individual label names.

The canonical order is `cover, defense, flick, hook, late_cut, lofted, pull, square_cut, straight, sweep`. The two scripts agree at every index. Startup checks the sets and aligns indices by name. Each model is loaded once per server process in evaluation mode. Model A uses the beta's sequential decoder, uniform indices, PIL bilinear resize and ImageNet normalization. B and C share one tensor produced by the supplied 30-frame sampler and transforms. The legacy sampler needs at least 20 readable frames at its default setting. Short or damaged clips surface a retryable error.

Each model produces a softmax probability vector. For each label the ensemble computes `(wA·pA + wB·pB + wC·pC + wD·pD) / (wA + wB + wC + wD)`. Results contain the highest three scores as percentages from 0 to 100. Their sum can be below 100 because seven classes are omitted.

## Detection, clipping and storage

Gemini receives the uploaded file through its Files API. Crease waits for the file to become active and requests a JSON array of shot numbers and start/end times in seconds. Pydantic validates the reply. The worker orders shots chronologically, applies the configured padding and clamps each range to the source duration. The worker skips detections with either timestamp outside the video. If all detections are skipped, the job completes with zero shots. An empty response or a single in-bounds detection still selects the entire video as Shot 1. A provider error produces a failed job with a retry message. [Gemini Files API](https://ai.google.dev/api/files)

FFmpeg exports H.264 video with optional AAC audio, a browser-compatible pixel format and fast-start MP4 layout. MKV inputs get a temporary MP4 copy for Gemini. The service trims result clips from the original. There is no application-level duration cutoff. File size, Gemini context, quota, and provider processing limits still apply.

Use **one Uvicorn worker** per storage directory. One background thread processes jobs in order and owns inference. JSON snapshots survive restarts. Restarting marks interrupted jobs as failed. The worker removes original uploads and intermediate conversions and requests deletion of the Gemini file. Finished clips and job records stay in `storage/clips/<job_id>/` and `storage/jobs/<job_id>.json` for revisiting results. A result link works for people who can reach the same app and backend. Anyone with such access and the link can view its clips.

## Configuration

Backend paths resolve relative to `backend/`. Process environment values take precedence over `backend/.env`.

| Setting | Default or meaning |
| --- | --- |
| `GEMINI_API_KEY` | Required for live shot detection. Keep it in the backend environment. |
| `GEMINI_MODEL` | Defaults to `gemini-3.5-flash-lite`. Choose a video-capable model available to your Google API project. |
| `LEGACY_CHECKPOINT`, `MODEL_B_CHECKPOINT`, `MODEL_C_CHECKPOINT` | Supplied paths listed in `.env.example` |
| `LEGACY_FRAMES`, `NEW_FRAMES` | 20 and 30. These match the training checkpoints. |
| `ENSEMBLE_WEIGHTS` | `1,1,1` in A, B, C order. Zero can disable a contribution. At least one weight must be positive. |
| `SHOT_PADDING_SECONDS` | 0.5 seconds on either side |
| `MAX_UPLOAD_MB` | 250, using 1,048,576 bytes per MB |
| `ALLOWED_FILE_TYPES` | Comma-separated subset of `.mp4,.mov,.avi,.mkv,.webm` |
| `CORS_ORIGINS` | Comma-separated frontend origins |
| `STORAGE_DIR` | `storage` |
| `FFMPEG_BIN`, `FFPROBE_BIN` | Optional absolute or backend-relative executable paths. Defaults use PATH or the installed Windows project-local tools. |
| `VITE_API_BASE` | Optional frontend setting for a separate API origin. Development and preview proxy `/api` to port 8001 by default. |

## API

Interactive request and response schemas are at [FastAPI docs](http://127.0.0.1:8001/docs).

| Method and endpoint | Contract |
| --- | --- |
| `POST /api/analyze` | Multipart field `video`. Returns HTTP 202 with `{"job_id":"<uuid>"}` once the upload is saved and queued. |
| `GET /api/jobs/{job_id}` | Returns `status`, integer `progress` (0–100), `results`, `frames`, optional `note` and `error`. Unknown job IDs return 404. |
| `GET /api/clips/{job_id}/{filename}` | Serves the exported MP4 with byte-range support for seeking. Use the `clip_url` from the job response. |
| `GET /api/health` | Returns device, loaded model count, frame counts, labels, accepted formats, size limit and whether a Gemini key is configured. |
| `POST /api/predict` | Beta-compatible synchronous single-shot endpoint. Its legacy response reports fractional confidence and `frames_analyzed: 20`. |

Job stages are `uploading` (including queued uploads), `detecting_shots`, `clipping`, `predicting`, `completed` and `failed`. A completed job contains one result per shot, for example:

```json
{
  "shot_id": 1,
  "start_time": 2.25,
  "end_time": 4.75,
  "clip_url": "/api/clips/<job_id>/shot_001.mp4",
  "top_predictions": [
    {"label": "cover", "confidence": 68.4},
    {"label": "straight", "confidence": 16.1},
    {"label": "lofted", "confidence": 5.2}
  ]
}
```

Upload validation returns 400 for an empty file, 413 for size and 415 for extension. Once accepted, unreadable video, detection and encoding failures appear in the job response. Retry a processing failure by uploading again. Retry a polling error on the existing result page.

## Verification and build

From `backend/`, run `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`. The tests use real FFmpeg and all three checkpoints. Gemini responses are controlled fixtures, so they run offline.

From `frontend/`, run `npm.cmd run build`. The output is in `dist/`. Use `npm.cmd run preview` to view the build locally. For deployment, route `/api` to FastAPI and configure the frontend host to serve `index.html` for React Router URLs, including direct shot-detail links.

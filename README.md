# AxonTrace

AI-powered synthetic media detection: scans images, video and audio for deepfake signals
(EfficientNet + ResNet + SVM ensemble, face/skin/frequency analysis, Grad-CAM heatmaps).

- **Web app:** Flask pages at `/`, `/image`, `/video`, `/audio`, `/history`
- **Live monitor:** `/live` - real-time camera, microphone and external-feed (snapshot URL) scanning with a rolling verdict
- **REST API:** `/api/v1` - upload scans, scan-from-URL and a real-time `/live` API - see [API.md](API.md)
- **Live demo:** https://huggingface.co/spaces/Hemanth996/deepshield

## Run locally

```bash
pip install -r requirements.txt
python app.py        # http://localhost:5000
```

The trained weights (`deepfake_model.pth`, `deepfake_model_video.pth`) are not stored in this
repo (`*.pth` is git-ignored); download them from the Hugging Face Space and place them in the
project root (or a `models/` folder).

## Docker

```bash
docker build -t axontrace .
docker run -p 7860:7860 axontrace
```

## Quick API test

```bash
curl -F "file=@face.jpg" http://localhost:5000/api/v1/scans/image
```

## Tests and CI/CD

```bash
pip install -r requirements-dev.txt
python -m pytest -q          # 37 tests; detectors are stubbed, no GPU or weights needed
```

`.github/workflows/ci.yml` runs on every push and pull request: lint, tests, and a Docker build.
Pushes to `main` that pass then deploy to the Hugging Face Space in one commit (model weights on the
Space are never touched) and wait for `/api/v1/health` to answer.

One-time setup: add a repository secret named `HF_TOKEN` (a Hugging Face token with write access to the
Space) under Settings -> Secrets and variables -> Actions.

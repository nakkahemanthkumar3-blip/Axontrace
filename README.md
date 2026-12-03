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

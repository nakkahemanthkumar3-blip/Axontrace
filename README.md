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

## Detector accuracy (measured)

The detector is a pretrained ViT classifier (`dima806/deepfake_vs_real_image_detection`) applied to a
face crop. The earlier EfficientNet weights measured at chance level (AUC 0.53) and were replaced.
Numbers below come from `tools/verify_pipeline.py` (a manual GitHub Actions workflow) on 100 real + 100 fake
faces from `Hemg/deepfake-and-real-images`:

| Mode | Real wrongly flagged | Fakes caught |
|---|---|---|
| Upload, close-up photos (cut-off 0.5) | 1-2% | 99% |
| Live, per simulated webcam frame (cut-off 0.99) | 13% | 94% |
| Live, 10-frame verdict | 0% | 100% |

Limits to keep in mind: these are the same kind of photos the model was trained on, and the "webcam" frames are
simulated, so real-world accuracy on new generators or unusual cameras will be lower. Re-run the workflow
with your own images before relying on a result.

### Generalization to unseen generators (measured, `tools/train_probe.py`)

AUC on 150 real + 150 fake images per test set (1.0 = perfect, 0.5 = coin flip):

| Test set | Deployed ViT | CLIP probe trained on GAN faces only | CLIP probe trained on GAN + two other generators (this one held out) |
|---|---|---|---|
| GAN-style faces (what the ViT was trained on) | 1.00 | 0.90 | n/a |
| Stable Diffusion inpainting | 0.44 | 0.62 | 0.82 |
| InsightFace face swap | 0.52 | 0.58 | 0.76 |
| Stable Diffusion text-to-image | 0.48 | 0.55 | 0.74 |

**Honest reading:** the deployed detector is excellent on GAN-style faces and no better than chance on diffusion and
face-swap images. Training on more kinds of fakes helps a lot (0.5 -> 0.75-0.82) but is still far from solved, and
webcam-style degradation lowers every number. Treat results on other generators with caution.

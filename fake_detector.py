"""Deepfake classifier used by the image, video and live scans.

Replaces the old EfficientNet weights, which measured at chance level (AUC ~0.5, "fake" for almost
everything). This is a pretrained ViT image classifier from the Hugging Face Hub; on 100 real + 100
fake faces it scored AUC 1.00 on clean photos and ~0.97 on simulated webcam frames cropped to the
face (see tools/compare_detectors.py).
"""
import os
import threading

import torch
from PIL import Image

MODEL_ID = os.environ.get('FAKE_MODEL_ID', 'dima806/deepfake_vs_real_image_detection')

_lock = threading.Lock()
_state = {}


def _load():
    with _lock:
        if not _state:
            from transformers import AutoImageProcessor, AutoModelForImageClassification
            print(f'[FakeDetector] Loading {MODEL_ID} ...')
            proc = AutoImageProcessor.from_pretrained(MODEL_ID)
            model = AutoModelForImageClassification.from_pretrained(MODEL_ID).eval()
            fake = [int(i) for i, name in model.config.id2label.items() if 'fake' in str(name).lower()]
            if len(fake) != 1:
                raise RuntimeError(f'Cannot tell which label means "fake": {model.config.id2label}')
            _state.update(proc=proc, model=model, fake_index=fake[0])
            print('[FakeDetector] Ready')
    return _state


def fake_probability(image_path):
    """Probability (0..1) that the image is a deepfake."""
    st = _load()
    img = Image.open(image_path).convert('RGB')
    with torch.no_grad():
        logits = st['model'](**st['proc'](images=img, return_tensors='pt')).logits
    return float(torch.softmax(logits, dim=1)[0][st['fake_index']])

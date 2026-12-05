"""Compare pretrained deepfake detectors from the Hugging Face Hub on real vs fake faces,
as-is and as a webcam would deliver them. Prints a table; nothing is saved.
"""
import os
import sys

import cv2
import numpy as np
import torch
from datasets import load_dataset
from PIL import Image
from sklearn.metrics import roc_auc_score
from transformers import AutoImageProcessor, AutoModelForImageClassification

sys.path.insert(0, os.getcwd())
from facecrop import crop_face  # noqa: E402

N = int(os.environ.get('N_PER_CLASS', '80'))
CANDIDATES = os.environ.get('CANDIDATES', ','.join([
    'dima806/deepfake_vs_real_image_detection',
    'prithivMLmods/Deep-Fake-Detector-v2-Model',
    'Wvolf/ViT_Deepfake_Detection',
    'prithivMLmods/Deepfake-Detection-Exp-02-21',
])).split(',')
rng = np.random.default_rng(0)
torch.set_num_threads(os.cpu_count() or 2)


def webcam_frame(pil):
    face = np.array(pil.convert('RGB').resize((230, 230)))
    bg = np.full((480, 640, 3), rng.integers(60, 200, 3), np.uint8)
    bg = cv2.GaussianBlur(bg + rng.integers(0, 25, bg.shape, dtype=np.uint8), (0, 0), 25)
    bg[120:350, 205:435] = face
    return cv2.GaussianBlur(bg, (3, 3), 0)


print('Loading dataset sample...', flush=True)
ds = load_dataset('Hemg/deepfake-and-real-images', split='train', streaming=True).shuffle(seed=1, buffer_size=2000)
want = {0: N, 1: N}                      # 0 = Fake, 1 = Real
os.makedirs('v', exist_ok=True)
variants = {'asis': [], 'webcam_full': [], 'webcam_crop': []}   # each: list of (is_fake, path)
i = 0
for row in ds:
    if want[row['label']] > 0:
        want[row['label']] -= 1
        pil = row['image'].convert('RGB')
        fake = 1 if row['label'] == 0 else 0
        a, w = f'v/a{i}.jpg', f'v/w{i}.jpg'
        pil.save(a, quality=95)
        cv2.imwrite(w, webcam_frame(pil), [cv2.IMWRITE_JPEG_QUALITY, 85])
        variants['asis'].append((fake, a))
        variants['webcam_full'].append((fake, w))
        c = crop_face(w)
        if c:
            variants['webcam_crop'].append((fake, c))
        i += 1
    if sum(want.values()) == 0:
        break
print({k: len(v) for k, v in variants.items()}, flush=True)


def fake_index(model):
    labels = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    hits = [k for k, v in labels.items() if any(t in v for t in ('fake', 'artificial', 'ai', 'synthetic'))
            and 'real' not in v and 'human' not in v]
    return (hits[0] if len(hits) == 1 else None), labels


def score(model, proc, idx, paths):
    out = []
    for s in range(0, len(paths), 16):
        imgs = [Image.open(p).convert('RGB') for p in paths[s:s + 16]]
        with torch.no_grad():
            logits = model(**proc(images=imgs, return_tensors='pt')).logits
        out.extend(torch.softmax(logits, 1)[:, idx].tolist())
    return np.array(out)


print(f"\n{'model':44s} {'input':12s} {'AUC':>6s} {'real->FAKE':>11s} {'fake->FAKE':>11s}  (threshold 0.5)")
for name in CANDIDATES:
    try:
        proc = AutoImageProcessor.from_pretrained(name)
        model = AutoModelForImageClassification.from_pretrained(name).eval()
        idx, labels = fake_index(model)
        if idx is None:
            print(f'{name}: cannot tell which label is "fake": {labels} - skipped')
            continue
        print(f'-- {name} labels={labels} fake_index={idx}', flush=True)
        for vname, items in variants.items():
            y = np.array([f for f, _ in items])
            s = score(model, proc, idx, [p for _, p in items])
            print(f"{name:44s} {vname:12s} {roc_auc_score(y, s):6.3f} {(s[y == 0] >= .5).mean():11.0%} "
                  f"{(s[y == 1] >= .5).mean():11.0%}", flush=True)
    except Exception as e:  # keep going: one broken candidate must not hide the rest
        print(f'{name}: FAILED {type(e).__name__}: {str(e)[:200]}', flush=True)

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
    'Wvolf/ViT_Deepfake_Detection',
])).split(',')
rng = np.random.default_rng(0)
torch.set_num_threads(os.cpu_count() or 2)


def webcam_frame(pil):
    face = np.array(pil.convert('RGB').resize((230, 230)))
    bg = np.full((480, 640, 3), rng.integers(60, 200, 3), np.uint8)
    bg = cv2.GaussianBlur(bg + rng.integers(0, 25, bg.shape, dtype=np.uint8), (0, 0), 25)
    bg[120:350, 205:435] = face
    return cv2.GaussianBlur(bg, (3, 3), 0)


def hard_frame(pil):
    """Dim room, sensor noise, heavy JPEG: a bad webcam."""
    f = webcam_frame(pil).astype(np.float32) * 0.75
    f += rng.normal(0, 6, f.shape)
    return np.clip(f, 0, 255).astype(np.uint8)


print('Loading dataset sample...', flush=True)
ds = load_dataset('Hemg/deepfake-and-real-images', split='train', streaming=True).shuffle(seed=1, buffer_size=2000)
want = {0: N, 1: N}                      # 0 = Fake, 1 = Real
os.makedirs('v', exist_ok=True)
variants = {'asis': [], 'webcam_crop': [], 'hard_crop': []}   # each: list of (is_fake, path)
i = 0
for row in ds:
    if want[row['label']] > 0:
        want[row['label']] -= 1
        pil = row['image'].convert('RGB')
        fake = 1 if row['label'] == 0 else 0
        a, w, h = f'v/a{i}.jpg', f'v/w{i}.jpg', f'v/h{i}.jpg'
        pil.save(a, quality=95)
        cv2.imwrite(w, webcam_frame(pil), [cv2.IMWRITE_JPEG_QUALITY, 85])
        cv2.imwrite(h, hard_frame(pil), [cv2.IMWRITE_JPEG_QUALITY, 60])
        variants['asis'].append((fake, a))
        for key, path in (('webcam_crop', w), ('hard_crop', h)):
            c = crop_face(path)
            variants[key].append((fake, c))     # None when no face is found
        i += 1
    if sum(want.values()) == 0:
        break
# keep only samples where a face was found in BOTH degraded versions, so all variants cover the same people
keep = [j for j in range(len(variants['asis'])) if variants['webcam_crop'][j][1] and variants['hard_crop'][j][1]]
print('faces found in both degraded frames:', len(keep), 'of', len(variants['asis']), flush=True)
variants = {k: [v[j] for j in keep] for k, v in variants.items()}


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


def report(label, y, sc):
    q = np.quantile(sc[y == 0], 0.95)            # threshold that lets only 5% of real faces through as FAKE
    row = f"{label:34s} AUC={roc_auc_score(y, sc):.3f}  thr@5%FPR={q:.3f} -> catches {(sc[y == 1] > q).mean():4.0%} of fakes |"
    for t in (0.5, 0.9, 0.99):
        row += f" t={t}: real {(sc[y == 0] >= t).mean():3.0%} / fake {(sc[y == 1] >= t).mean():3.0%} |"
    print(row, flush=True)


scores = {}
for name in CANDIDATES:
    try:
        proc = AutoImageProcessor.from_pretrained(name)
        model = AutoModelForImageClassification.from_pretrained(name).eval()
        idx, labels = fake_index(model)
        if idx is None:
            print(f'{name}: cannot tell which label is "fake": {labels} - skipped')
            continue
        print(f'-- {name} labels={labels} fake_index={idx}', flush=True)
        scores[name] = {}
        for vname, items in variants.items():
            y = np.array([f for f, _ in items])
            scores[name][vname] = score(model, proc, idx, [p for _, p in items])
            report(f'{name.split("/")[1][:20]} / {vname}', y, scores[name][vname])
    except Exception as e:  # keep going: one broken candidate must not hide the rest
        print(f'{name}: FAILED {type(e).__name__}: {str(e)[:200]}', flush=True)

if len(scores) >= 2:
    print('\n-- average of all successful models')
    for vname, items in variants.items():
        y = np.array([f for f, _ in items])
        report(f'mean / {vname}', y, np.mean([scores[n][vname] for n in scores], axis=0))

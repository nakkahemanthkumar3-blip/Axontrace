"""Measure the real model on real vs fake faces, as-is and as a webcam would deliver them.

Runs in GitHub Actions (the weights live on the Hugging Face Space). Prints a table; nothing is saved.
"""
import io
import os
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.getcwd())
import contextlib  # noqa: E402

from datasets import load_dataset  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import ensemble  # noqa: E402
from biometric import run_biometric_checks  # noqa: E402
from facecrop import crop_face  # noqa: E402

N = int(os.environ.get('N_PER_CLASS', '120'))
rng = np.random.default_rng(0)


def webcam_frame(pil):
    """Put the face into a 640x480 room and degrade it like a webcam + the live page's JPEG step."""
    face = np.array(pil.convert('RGB').resize((230, 230)))
    bg = np.full((480, 640, 3), rng.integers(60, 200, 3), np.uint8)
    bg = cv2.GaussianBlur(bg + rng.integers(0, 25, bg.shape, dtype=np.uint8), (0, 0), 25)
    y, x = 120, 205
    bg[y:y + 230, x:x + 230] = face
    bg = cv2.GaussianBlur(bg, (3, 3), 0)
    return bg


def score_path(path):
    with contextlib.redirect_stdout(io.StringIO()):
        a = ensemble.predict_efficientnet(path)
        v = ensemble.predict_video_model(path)
    return a, (v if v is not None else float('nan'))


print('Loading dataset sample...', flush=True)
ds = load_dataset('Hemg/deepfake-and-real-images', split='train', streaming=True).shuffle(seed=1, buffer_size=2000)
want = {0: N, 1: N}      # 0 = Fake, 1 = Real
items = []
for row in ds:
    if want[row['label']] > 0:
        want[row['label']] -= 1
        items.append((row['label'], row['image'].convert('RGB')))
    if sum(want.values()) == 0:
        break
print(f'Got {len(items)} images', flush=True)

rows = {k: {'label': [], 'img': [], 'vid': [], 'bio': []} for k in ('asis', 'webcam_full', 'webcam_crop')}
nocrop = 0
for label, pil in items:
    fake = 1 if label == 0 else 0
    pil.save('a.jpg', quality=95)
    wf = webcam_frame(pil)
    cv2.imwrite('w.jpg', wf, [cv2.IMWRITE_JPEG_QUALITY, 85])
    c = crop_face('w.jpg')
    variants = {'asis': 'a.jpg', 'webcam_full': 'w.jpg'}
    if c:
        variants['webcam_crop'] = c
    else:
        nocrop += 1
    for name, path in variants.items():
        a, v = score_path(path)
        with contextlib.redirect_stdout(io.StringIO()):
            b = run_biometric_checks(path)['biometric_score']
        r = rows[name]
        r['label'].append(fake); r['img'].append(a); r['vid'].append(v); r['bio'].append(b)
    if c:
        os.remove(c)

print(f'\nwebcam frames where no face was found for cropping: {nocrop}/{len(items)}\n')
print(f"{'input':14s} {'signal':12s} {'n':>4s} {'mean(real)':>10s} {'mean(fake)':>10s} {'AUC':>6s} "
      f"{'real>=.45':>10s} {'fake>=.45':>10s}")
for name, r in rows.items():
    y = np.array(r['label'])
    sigs = {'image-model': np.array(r['img']), 'video-model': np.array(r['vid']), 'biometric': np.array(r['bio'])}
    sigs['mean(i,v)'] = (sigs['image-model'] + sigs['video-model']) / 2
    sigs['max(i,v)'] = np.maximum(sigs['image-model'], sigs['video-model'])
    for sname, s in sigs.items():
        if np.isnan(s).any() or len(set(y)) < 2:
            continue
        print(f"{name:14s} {sname:12s} {len(y):4d} {s[y == 0].mean():10.3f} {s[y == 1].mean():10.3f} "
              f"{roc_auc_score(y, s):6.3f} {(s[y == 0] >= .45).mean():10.0%} {(s[y == 1] >= .45).mean():10.0%}")

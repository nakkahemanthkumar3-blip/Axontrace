"""End-to-end check of the real detector pipeline (detector.detect_image) on real vs fake faces.

Reports (1) upload-mode accuracy on clean photos, (2) live-mode per-frame behaviour on simulated
webcam frames, (3) simulated 10-frame live streams run through the same verdict rule as the live API.
"""
import contextlib
import io
import os
import sys

import cv2
import numpy as np
from datasets import load_dataset

sys.path.insert(0, os.getcwd())
import detector  # noqa: E402
from facecrop import crop_face_info  # noqa: E402
from fake_detector import fake_probability  # noqa: E402
import live  # noqa: E402

N = int(os.environ.get('N_PER_CLASS', '100'))
rng = np.random.default_rng(0)


def webcam_frame(pil):
    face = np.array(pil.convert('RGB').resize((230, 230)))
    bg = np.full((480, 640, 3), rng.integers(60, 200, 3), np.uint8)
    bg = cv2.GaussianBlur(bg + rng.integers(0, 25, bg.shape, dtype=np.uint8), (0, 0), 25)
    bg[120:350, 205:435] = face
    return cv2.GaussianBlur(bg, (3, 3), 0)


def run(path, live_mode):
    with contextlib.redirect_stdout(io.StringIO()):
        return detector.detect_image(path, live=live_mode)


ds = load_dataset('Hemg/deepfake-and-real-images', split='train', streaming=True).shuffle(seed=7, buffer_size=2000)
want = {0: N, 1: N}
sweep = {0: [], 1: []}   # label -> [(share, p_whole, p_crop or None)]
up = {0: [], 1: []}      # label -> [(is_fake_pred)]
paths = {0: [], 1: []}   # label -> [was the face cropped?]
fr = {0: [], 1: []}      # label -> [fake_probability or None]
for row in ds:
    lab = row['label']                       # 0 = Fake, 1 = Real
    if want[lab] <= 0:
        continue
    want[lab] -= 1
    pil = row['image'].convert('RGB')
    pil.save('u.jpg', quality=95)
    c, share = crop_face_info('u.jpg')
    with contextlib.redirect_stdout(io.StringIO()):
        pw = fake_probability('u.jpg')
        pc = fake_probability(c) if c else None
    sweep[lab].append((share, pw, pc))
    if c:
        os.remove(c)
    d = run('u.jpg', False)
    up[lab].append(d['result'] == 'FAKE')
    paths[lab].append(d['scores']['cropped'])
    cv2.imwrite('w.jpg', webcam_frame(pil), [cv2.IMWRITE_JPEG_QUALITY, 85])
    fr[lab].append(run('w.jpg', True)['fake_probability'])
    if sum(want.values()) == 0:
        break

print('\n== Upload mode (clean photos, cut-off 0.5)')
print(f"photos treated as close-ups (not cropped): real {1 - np.mean(paths[1]):.0%}, fake {1 - np.mean(paths[0]):.0%}")
print(f"real flagged FAKE: {np.mean(up[1]):.0%}   fakes caught: {np.mean(up[0]):.0%}   (n={len(up[0])}+{len(up[1])})")

print('\n== Upload sweep: treat a photo as a close-up (judge whole image at 0.5) when the face box covers at least C of it,')
print('   otherwise crop to the face and use 0.99')
shares = [x[0] for lab in (0, 1) for x in sweep[lab] if x[2] is not None]
print(f"face-box share quantiles (10/25/50/75/90%): {np.round(np.quantile(shares, [.1, .25, .5, .75, .9]), 3).tolist()}")
for C in (0.0, 0.05, 0.08, 0.12, 0.2, 0.3, 1.01):
    out = []
    for lab in (1, 0):
        flags = []
        for share, pw, pc in sweep[lab]:
            flags.append((pc >= 0.99) if (pc is not None and share < C) else (pw >= 0.5))
        out.append(np.mean(flags))
    print(f"C={C:4.2f}: real flagged FAKE {out[0]:4.0%}   fakes caught {out[1]:4.0%}")

print('\n== Live mode, per frame (simulated webcam frames, cut-off 0.99)')
for lab, name in ((1, 'real'), (0, 'fake')):
    seen = [p for p in fr[lab] if p is not None]
    print(f"{name}: face found in {len(seen)}/{len(fr[lab])} frames; flagged {np.mean([p >= 0.99 for p in seen]):.0%} of those")

print('\n== Live mode, simulated 10-frame streams through the live API verdict rule')
for lab, name in ((1, 'real'), (0, 'fake')):
    seen = [p for p in fr[lab] if p is not None]
    verdicts = []
    for _ in range(300):
        pick = rng.choice(seen, size=10, replace=True)
        s = {'scores': [float(x) for x in pick], 'kind': 'image', 'total': 10}
        verdicts.append(live._summary(s)['verdict'])
    print(f"{name} streams -> FAKE verdict in {np.mean([v == 'FAKE' for v in verdicts]):.0%} of 300 trials")
print("(frames in a stream are drawn from different people here; one real person's frames are more alike, "
      "so treat the real-stream figure as optimistic)")

"""Free, CPU-only research run: does a lightweight head on frozen CLIP features generalize to unseen
generators better than the deployed detector, and does camera-style augmentation help?

Datasets: Hemg/deepfake-and-real-images (GAN-style faces) and OpenRL/DeepFakeFace (three diffusion/swap
generators + real IMDB-WIKI photos). Reports AUC for every train/test combination. Nothing is saved.
"""
import os
import random
import sys
import zipfile

import cv2
import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoImageProcessor, AutoModelForImageClassification, CLIPModel, CLIPProcessor

N = int(os.environ.get('N_PER_SOURCE') or 300)
random.seed(0)
rng = np.random.default_rng(0)
torch.set_num_threads(os.cpu_count() or 2)
GENS = ['inpainting', 'insight', 'text2img']


# ── capture-matched degradation: what a webcam / compressed stream does to ANY image ──────────────
def degrade(pil):
    a = np.array(pil.convert('RGB'))
    h, w = a.shape[:2]
    s = int(rng.integers(160, 321))
    a = cv2.resize(cv2.resize(a, (s, s), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
    sig = rng.uniform(0, 1.2)
    if sig > 0.2:
        a = cv2.GaussianBlur(a, (0, 0), sig)
    a = a.astype(np.float32) * rng.uniform(0.7, 1.05) + rng.normal(0, rng.uniform(0, 6), a.shape)
    a = np.clip(a, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode('.jpg', a[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(55, 96))])
    return Image.fromarray(cv2.imdecode(buf, 1)[:, :, ::-1])


# ── data ───────────────────────────────────────────────────────────────────────────────────────────
print('Loading data...', flush=True)
src = {}    # name -> list of PIL images


def from_zip(name):
    path = hf_hub_download('OpenRL/DeepFakeFace', f'{name}.zip', repo_type='dataset')
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.lower().endswith(('.jpg', '.jpeg', '.png'))]
        random.shuffle(names)
        out = []
        for n in names[:N]:
            try:
                out.append(Image.open(z.open(n)).convert('RGB').resize((256, 256)))
            except Exception:
                pass
    os.remove(path)
    return out


ds = load_dataset('Hemg/deepfake-and-real-images', split='train', streaming=True).shuffle(seed=3, buffer_size=2000)
src['A_real'], src['A_fake'] = [], []
for row in ds:
    k = 'A_real' if row['label'] == 1 else 'A_fake'
    if len(src[k]) < N:
        src[k].append(row['image'].convert('RGB').resize((256, 256)))
    if len(src['A_real']) >= N and len(src['A_fake']) >= N:
        break
src['wiki'] = from_zip('wiki')
for g in GENS:
    src[g] = from_zip(g)
print({k: len(v) for k, v in src.items()}, flush=True)

# split each source in half: train / test
half = {k: len(v) // 2 for k, v in src.items()}
split = {k: {'train': v[:half[k]], 'test': v[half[k]:]} for k, v in src.items()}

# ── features ───────────────────────────────────────────────────────────────────────────────────────
clip = CLIPModel.from_pretrained('openai/clip-vit-base-patch16').eval()
cproc = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch16')
dname = 'dima806/deepfake_vs_real_image_detection'
dproc = AutoImageProcessor.from_pretrained(dname)
dmodel = AutoModelForImageClassification.from_pretrained(dname).eval()
dfake = [int(i) for i, n in dmodel.config.id2label.items() if 'fake' in str(n).lower()][0]


def clip_feats(imgs):
    out = []
    for i in range(0, len(imgs), 32):
        with torch.no_grad():
            px = cproc(images=imgs[i:i + 32], return_tensors='pt')['pixel_values']
            f = clip.visual_projection(clip.vision_model(pixel_values=px).pooler_output)
        out.append(torch.nn.functional.normalize(f, dim=-1).numpy())
    return np.concatenate(out) if out else np.zeros((0, 512))


def dima_probs(imgs):
    out = []
    for i in range(0, len(imgs), 32):
        with torch.no_grad():
            lg = dmodel(**dproc(images=imgs[i:i + 32], return_tensors='pt')).logits
        out.extend(torch.softmax(lg, 1)[:, dfake].tolist())
    return np.array(out)


F = {}      # (source, part, condition) -> features ; D: same for the deployed detector's probability
D = {}
for k, parts in split.items():
    for part, imgs in parts.items():
        deg = [degrade(im) for im in imgs]
        F[(k, part, 'clean')], F[(k, part, 'deg')] = clip_feats(imgs), clip_feats(deg)
        if part == 'test':
            D[(k, 'clean')], D[(k, 'deg')] = dima_probs(imgs), dima_probs(deg)
    print('features done:', k, flush=True)


ENSEMBLE = os.environ.get('ENSEMBLE') == '1'


def run_ensemble():
    """Leave-one-generator-out: does ViT + CLIP head beat either alone on a generator the head never saw?"""
    reals = ['A_real', 'wiki']
    fakes = ['A_fake'] + GENS
    cond = 'deg'                                           # judge on webcam-style frames, the live case
    rows = []
    print('\n=== ENSEMBLE (held-out generator, webcam-degraded) ===')
    print('real test images:', sum(len(F[(r, 'test', cond)]) for r in reals))
    for held in fakes:
        head = fit([(n, 1) for n in fakes if n != held] + [(n, 0) for n in reals], ['clean', 'deg'])
        rs_h = np.concatenate([head(F[(r, 'test', cond)]) for r in reals])
        rs_v = np.concatenate([D[(r, cond)] for r in reals])
        fs_h, fs_v = head(F[(held, 'test', cond)]), D[(held, cond)]
        # score -> "how unusual vs real images": share of real test scores that are lower (0..1)
        def pct(real, x):
            return np.searchsorted(np.sort(real), x) / len(real)
        out = {}
        for name, rr, ff in [('vit', rs_v, fs_v), ('head', rs_h, fs_h)]:
            out[name] = (rr, ff)
        pr_v, pf_v, pr_h, pf_h = pct(rs_v, rs_v), pct(rs_v, fs_v), pct(rs_h, rs_h), pct(rs_h, fs_h)
        out['mean'] = ((pr_v + pr_h) / 2, (pf_v + pf_h) / 2)
        out['max'] = (np.maximum(pr_v, pr_h), np.maximum(pf_v, pf_h))
        line = {'held_out': held}
        for name, (rr, ff) in out.items():
            y = np.r_[np.zeros(len(rr)), np.ones(len(ff))]
            sc = np.r_[rr, ff]
            thr = np.quantile(rr, 0.90)                    # operating point: ~10% of real images flagged
            line[name] = (round(roc_auc_score(y, sc), 3), round(float((ff > thr).mean()), 3))
        rows.append(line)
        print(line, flush=True)
    print('\nformat: (AUC, share of fakes caught when 10% of real images are flagged)')
    for name in ['vit', 'head', 'mean', 'max']:
        print(f'{name:5s} mean AUC {np.mean([r[name][0] for r in rows]):.3f}  mean catch@10%FP {np.mean([r[name][1] for r in rows]):.3f}')


def stack(items, part, conds):
    X, y = [], []
    for name, label in items:
        for c in conds:
            f = F[(name, part, c)]
            X.append(f)
            y += [label] * len(f)
    return np.concatenate(X), np.array(y)


def fit(items, conds):
    X, y = stack(items, 'train', conds)
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(max_iter=3000, C=0.5).fit(sc.transform(X), y)
    return lambda Z: clf.predict_proba(sc.transform(Z))[:, 1]


if ENSEMBLE:
    run_ensemble()
    sys.exit(0)



def save_ensemble():
    """Head trained on the TRAIN halves of every source; calibration scores from the held-out REAL test halves,
    so the operating point (about 10% of real frames flagged) is set on images neither model was fitted on."""
    reals = ['A_real', 'wiki']
    fakes = ['A_fake'] + GENS
    head = fit([(n, 1) for n in fakes] + [(n, 0) for n in reals], ['clean', 'deg'])
    real_v = np.sort(np.concatenate([D[(r, 'deg')] for r in reals]))
    real_h_raw = np.concatenate([head(F[(r, 'test', 'deg')]) for r in reals])
    real_h = np.sort(real_h_raw)
    pv = np.searchsorted(real_v, np.concatenate([D[(r, 'deg')] for r in reals])) / len(real_v)
    ph = np.searchsorted(real_h, real_h_raw) / len(real_h)
    thr = float(np.quantile(np.maximum(pv, ph), 0.90))
    # parameters of the head itself (refit with the same recipe to export weights)
    X, y = stack([(n, 1) for n in fakes] + [(n, 0) for n in reals], 'train', ['clean', 'deg'])
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(max_iter=3000, C=0.5).fit(sc.transform(X), y)
    os.makedirs('out', exist_ok=True)
    np.savez('out/live_ensemble.npz', mean=sc.mean_, scale=sc.scale_, coef=clf.coef_[0], intercept=clf.intercept_,
             backbone='openai/clip-vit-base-patch16', vit_real=real_v, head_real=real_h, threshold=thr)
    print('saved out/live_ensemble.npz  threshold', round(thr, 4), ' real calibration images', len(real_v))


if os.environ.get('SAVE_ENSEMBLE') == '1':
    save_ensemble()
    sys.exit(0)


def auc_probe(model, fake_items, real_items, cond):
    X, y = stack([(n, 1) for n in fake_items] + [(n, 0) for n in real_items], 'test', [cond])
    return roc_auc_score(y, model(X))


def auc_dima(fake_items, real_items, cond):
    s = np.concatenate([D[(n, cond)] for n in fake_items + real_items])
    y = np.concatenate([np.ones(len(D[(n, cond)])) if n in fake_items else np.zeros(len(D[(n, cond)])) for n in fake_items + real_items])
    return roc_auc_score(y, s)


# label 1 = fake. Test sets: (name, fake sources, real sources)
tests = [('GAN faces (set A)', ['A_fake'], ['A_real'])] + [(f'DFF {g}', [g], ['wiki']) for g in GENS]

A = [('A_fake', 1), ('A_real', 0)]
rows = []
m_a_clean = fit(A, ['clean'])
m_a_aug = fit(A, ['clean', 'deg'])
print('\nAUC (1.000 = perfect, 0.500 = coin flip).  "deg" = test images passed through webcam-style degradation')
print(f"{'test set':20s} {'cond':5s} | {'deployed ViT':>12s} | {'probe: A clean':>14s} | {'probe: A +aug':>13s} | {'probe: A+2 gens +aug (this gen held out)':>40s}")
for tname, fk, rl in tests:
    held = fk[0] if fk[0] in GENS else None
    if held:
        others = [g for g in GENS if g != held]
        m_loo = fit(A + [(g, 1) for g in others] + [('wiki', 0)], ['clean', 'deg'])
    else:
        m_loo = fit(A + [(g, 1) for g in GENS] + [('wiki', 0)], ['clean', 'deg'])
    for cond in ('clean', 'deg'):
        print(f"{tname:20s} {cond:5s} | {auc_dima(fk, rl, cond):12.3f} | {auc_probe(m_a_clean, fk, rl, cond):14.3f} | "
              f"{auc_probe(m_a_aug, fk, rl, cond):13.3f} | {auc_probe(m_loo, fk, rl, cond):40.3f}", flush=True)
print('\n(For the GAN row the last column was trained on set A plus all three DFF generators, so it is not held-out there.)')

# ── optional: save a final head trained on EVERYTHING (both halves), webcam-degraded + clean ─────────
if os.environ.get('SAVE_HEAD'):
    X, y = [], []
    for name in split:
        label = 0 if name in ('A_real', 'wiki') else 1
        for part in ('train', 'test'):
            for c in ('clean', 'deg'):
                f = F[(name, part, c)]
                X.append(f)
                y += [label] * len(f)
    X, y = np.concatenate(X), np.array(y)
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(max_iter=3000, C=0.5).fit(sc.transform(X), y)
    os.makedirs('out', exist_ok=True)
    np.savez('out/live_head.npz', mean=sc.mean_, scale=sc.scale_, coef=clf.coef_[0], intercept=clf.intercept_,
             backbone='openai/clip-vit-base-patch16')
    print('saved out/live_head.npz  (train samples:', len(y), ')')
sys.exit(0)

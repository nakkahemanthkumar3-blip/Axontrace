"""Frame judge for live camera and video: the deployed ViT plus a second detector, combined by taking the higher score.

Why: the ViT is near-perfect on GAN-style faces but weak on diffusion / face-swap images it never saw. A small head
on frozen CLIP features, trained on several generators with webcam-style degradation, is better on those. Measured one
held-out generator at a time (tools/train_probe.py ENSEMBLE=1, webcam-degraded, 10% of real frames flagged):
  ViT alone : mean AUC 0.70, fakes caught 31.5%     max(ViT, head): mean AUC 0.76, fakes caught 44.5%
  GAN faces : ViT 0.998 -> combined 0.997 (nothing lost)

Each score is turned into "share of real calibration images that score lower", the larger of the two is compared with a
threshold fixed so that about 10% of real calibration frames are flagged, and the result is mapped back onto the same
0..1 scale the rest of the app uses (the threshold lands exactly on detector.FRAME_THRESHOLD).

On by default when models/live_ensemble.npz exists; USE_LIVE_ENSEMBLE=0 turns it off. Any failure returns None and the
app falls back to the ViT alone.
"""
import os
import threading

ENSEMBLE_PATH = os.environ.get('LIVE_ENSEMBLE_PATH', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'live_ensemble.npz'))
_lock = threading.Lock()
_state = {}


def enabled():
    return os.environ.get('USE_LIVE_ENSEMBLE', '1') != '0' and os.path.exists(ENSEMBLE_PATH)


def calibrated_score(vit_p, head_p, vit_real, head_real, threshold, at=0.99):
    """Pure function (tested): combine two probabilities into one score whose cut-off is `at`."""
    import numpy as np
    s = max(float(np.searchsorted(vit_real, vit_p)) / len(vit_real), float(np.searchsorted(head_real, head_p)) / len(head_real))
    if s > threshold:
        return at + (1.0 - at) * (s - threshold) / max(1.0 - threshold, 1e-9)
    return at * s / max(threshold, 1e-9) - (1e-9 if s == threshold else 0.0)


def _load():
    with _lock:
        if not _state:
            import numpy as np
            import torch
            from transformers import CLIPModel, CLIPProcessor
            d = np.load(ENSEMBLE_PATH, allow_pickle=False)
            name = str(d['backbone'])
            _state.update(
                torch=torch, np=np, d={k: d[k] for k in d.files if k != 'backbone'},
                clip=CLIPModel.from_pretrained(name).eval(), proc=CLIPProcessor.from_pretrained(name))
    return _state


def head_probability(image_path):
    st = _load()
    torch, np, d = st['torch'], st['np'], st['d']
    from PIL import Image
    img = Image.open(image_path).convert('RGB')
    with torch.no_grad():
        px = st['proc'](images=[img], return_tensors='pt')['pixel_values']
        f = st['clip'].visual_projection(st['clip'].vision_model(pixel_values=px).pooler_output)
        f = torch.nn.functional.normalize(f, dim=-1).numpy()[0]
    z = float(((f - d['mean']) / d['scale']) @ d['coef'] + d['intercept'][0])
    return float(1.0 / (1.0 + np.exp(-z)))


def judge_frame(image_path, vit_p, at=0.99):
    """Returns {'score', 'head'} (score on the app's 0..1 scale, cut-off `at`), or None when the ensemble is off/unavailable."""
    if not enabled():
        return None
    try:
        st = _load()
        d = st['d']
        head_p = head_probability(image_path)
        score = calibrated_score(vit_p, head_p, d['vit_real'], d['head_real'], float(d['threshold']), at)
        return {'score': min(max(score, 0.0), 1.0), 'head': head_p}
    except Exception as e:                                   # never break a scan because of the extra detector
        print(f'[LiveEnsemble] unavailable: {e}')
        return None

"""Optional second opinion: a small head trained on frozen CLIP features (tools/train_probe.py).

Why: the main ViT detector is near chance on diffusion / face-swap images it never saw, while this head,
trained on several generators plus webcam-style degradation, reached AUC 0.74-0.82 on held-out ones
(clean) but is weaker on GAN-style faces. So it is reported next to the ViT result instead of replacing it.

Off by default (it downloads CLIP, ~600 MB). Turn on with USE_LIVE_HEAD=1 and a file at
models/live_head.npz (or LIVE_HEAD_PATH). If anything is missing, head_probability() returns None and
the app behaves exactly as before.
"""
import os
import threading

HEAD_PATH = os.environ.get('LIVE_HEAD_PATH', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'live_head.npz'))
_lock = threading.Lock()
_state = {}


def enabled():
    return os.environ.get('USE_LIVE_HEAD') == '1' and os.path.exists(HEAD_PATH)


def _load():
    with _lock:
        if not _state:
            import numpy as np
            import torch
            from transformers import CLIPModel, CLIPProcessor
            data = np.load(HEAD_PATH, allow_pickle=False)
            name = str(data['backbone'])
            _state.update(
                torch=torch, data={k: data[k] for k in ('mean', 'scale', 'coef', 'intercept')},
                clip=CLIPModel.from_pretrained(name).eval(), proc=CLIPProcessor.from_pretrained(name))
    return _state


def head_probability(image_path):
    """Probability (0..1) of fake from the CLIP head, or None when the head is off or unavailable."""
    if not enabled():
        return None
    try:
        import numpy as np
        from PIL import Image
        st = _load()
        torch, d = st['torch'], st['data']
        img = Image.open(image_path).convert('RGB')
        with torch.no_grad():
            px = st['proc'](images=[img], return_tensors='pt')['pixel_values']
            f = st['clip'].visual_projection(st['clip'].vision_model(pixel_values=px).pooler_output)
            f = torch.nn.functional.normalize(f, dim=-1).numpy()[0]
        z = float(((f - d['mean']) / d['scale']) @ d['coef'] + d['intercept'][0])
        return float(1.0 / (1.0 + np.exp(-z)))
    except Exception as e:                                   # never break a scan because of the extra signal
        print(f'[LiveHead] unavailable: {e}')
        return None

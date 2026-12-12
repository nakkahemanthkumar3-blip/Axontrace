"""End-to-end check with the REAL detector: image, video and audio uploads through the REST API and the
legacy page routes, using real/fake face photos from a public dataset. Prints a report; exits non-zero on
any server error or malformed response (wrong verdicts are reported, not fatal)."""
import io
import os
import sys
import tempfile
import wave

import cv2
import numpy as np
from datasets import load_dataset

sys.path.insert(0, os.getcwd())
work = tempfile.mkdtemp(prefix='e2e-')
import database  # noqa: E402

database.DB_PATH = os.path.join(work, 'e2e.db')
import app as app_module  # noqa: E402

app_module.app.config['TESTING'] = True
app_module.app.config['UPLOAD_FOLDER'] = os.path.join(work, 'uploads')
os.makedirs(app_module.app.config['UPLOAD_FOLDER'], exist_ok=True)
client = app_module.app.test_client()
problems = []


def check(cond, msg):
    if not cond:
        problems.append(msg)
        print('  !! ' + msg)


def post(path, name, data):
    return client.post(path, data={'file': (io.BytesIO(data), name)}, content_type='multipart/form-data')


# ── sample data ──────────────────────────────────────────────────────────────
ds = load_dataset('Hemg/deepfake-and-real-images', split='train', streaming=True).shuffle(seed=11, buffer_size=1000)
faces = {0: [], 1: []}                       # 0 = Fake, 1 = Real
for row in ds:
    if len(faces[row['label']]) < 8:
        faces[row['label']].append(row['image'].convert('RGB'))
    if all(len(v) == 8 for v in faces.values()):
        break


def jpeg(pil):
    b = io.BytesIO()
    pil.save(b, 'JPEG', quality=92)
    return b.getvalue()


def make_video(pil, seconds=4, fps=20):
    path = os.path.join(work, f'v{id(pil)}.mp4')
    frame = np.array(pil.resize((480, 480)))[:, :, ::-1]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (480, 480))
    rng = np.random.default_rng(0)
    for i in range(seconds * fps):
        m = np.float32([[1, 0, rng.integers(-3, 4)], [0, 1, rng.integers(-3, 4)]])
        vw.write(cv2.warpAffine(frame, m, (480, 480), borderMode=cv2.BORDER_REPLICATE))
    vw.release()
    return open(path, 'rb').read()


# ── images ───────────────────────────────────────────────────────────────────
print('\n== IMAGE uploads (REST /api/v1/scans/image)')
ok = {0: 0, 1: 0}
for label, name in ((1, 'real'), (0, 'fake')):
    for i, pil in enumerate(faces[label]):
        r = post('/api/v1/scans/image', f'{name}{i}.jpg', jpeg(pil))
        check(r.status_code == 201, f'image {name}{i}: HTTP {r.status_code} {r.get_data(as_text=True)[:150]}')
        if r.status_code == 201:
            j = r.get_json()
            check(j['result'] in ('REAL', 'FAKE') and 0 <= j['confidence'] <= 1, f'image {name}{i}: bad payload {j}')
            ok[label] += (j['result'] == ('REAL' if label == 1 else 'FAKE'))
print(f"real photos judged REAL: {ok[1]}/8   fake photos judged FAKE: {ok[0]}/8")

print('\n== IMAGE legacy page route (/scan/image) + broken file handling')
r = post('/scan/image', 'real0.jpg', jpeg(faces[1][0]))
j = r.get_json()
check(r.status_code == 200 and j.get('result') in ('REAL', 'FAKE'), f'legacy image: {r.status_code} {j}')
print('legacy result:', {k: j.get(k) for k in ('result', 'percent', 'model_score', 'biometric_score', 'face_used')})
r = post('/api/v1/scans/image', 'bad.jpg', b'not an image at all')
check(r.status_code in (422, 400), f'garbage image should be rejected cleanly, got {r.status_code}')
print('garbage .jpg ->', r.status_code, r.get_json())

# ── video ────────────────────────────────────────────────────────────────────
print('\n== VIDEO uploads (REST /api/v1/scans/video)')
for label, name in ((1, 'real'), (0, 'fake')):
    for i in range(2):
        r = post('/api/v1/scans/video', f'{name}{i}.mp4', make_video(faces[label][i]))
        check(r.status_code == 201, f'video {name}{i}: HTTP {r.status_code} {r.get_data(as_text=True)[:200]}')
        if r.status_code == 201:
            j = r.get_json()
            d = j.get('details', {})
            print(f"{name}{i}: {j['result']} {j['percent']}  frames flagged {d.get('frames_fake')}/{d.get('frames_total')}")
            check(j['result'] in ('REAL', 'FAKE'), f'video {name}{i}: bad payload')
print('\n== VIDEO legacy page route (/scan/video)')
r = post('/scan/video', 'real0.mp4', make_video(faces[1][0]))
j = r.get_json()
check(r.status_code == 200 and j.get('result') in ('REAL', 'FAKE'), f'legacy video: {r.status_code} {str(j)[:200]}')
print('legacy video:', {k: j.get(k) for k in ('result', 'percent', 'frames_fake', 'frames_total')}, 'frames listed:', len(j.get('frames', [])))
r = post('/api/v1/scans/video', 'noface.mp4', make_video(__import__('PIL.Image', fromlist=['Image']).fromarray(np.full((200, 200, 3), 90, np.uint8))))
print('video with no face ->', r.status_code, (r.get_json() or {}).get('error', {}).get('message') or (r.get_json() or {}).get('result'))
check(r.status_code in (201, 422), f'no-face video must not crash, got {r.status_code}')

# ── audio ────────────────────────────────────────────────────────────────────
print('\n== AUDIO upload (synthetic tone + noise, 3 s)')
sr = 16000
t = np.arange(sr * 3) / sr
sig = (0.3 * np.sin(2 * np.pi * 180 * t) + 0.05 * np.random.default_rng(1).standard_normal(t.size)) * 32767
buf = io.BytesIO()
with wave.open(buf, 'wb') as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(sig.astype('<i2').tobytes())
r = post('/api/v1/scans/audio', 'tone.wav', buf.getvalue())
check(r.status_code in (201, 422), f'audio: HTTP {r.status_code} {r.get_data(as_text=True)[:200]}')
print('audio ->', r.status_code, {k: (r.get_json() or {}).get(k) for k in ('result', 'percent')})

# ── history ──────────────────────────────────────────────────────────────────
print('\n== HISTORY')
j = client.get('/api/v1/scans?limit=100').get_json()
print('scans stored:', len(j['items']), ' by type:', {t: sum(1 for i in j['items'] if i['file_type'] == t) for t in ('image', 'video', 'audio')})
check(client.get('/history').status_code == 200, '/history page failed')

print('\nPROBLEMS:' if problems else '\nALL STRUCTURAL CHECKS PASSED', *problems, sep='\n  ')
sys.exit(1 if problems else 0)

"""Real-time scanning API (mounted at /api/v1/live).

Designed for streams: a browser camera/microphone, or any external system that
pushes frames or exposes a snapshot URL. Each call scans one frame / audio chunk,
and the server keeps a rolling window per session so the verdict is stable.

POST   /api/v1/live/frame     (frames with no face are reported as {"no_face": true} and ignored)
                              multipart "file" (jpg/png/webp)  OR  JSON {"url": "..."} (external snapshot)
POST   /api/v1/live/audio     multipart "file" (webm/ogg/wav/mp3/m4a chunk of a few seconds)
GET    /api/v1/live/session/<id>
DELETE /api/v1/live/session/<id>

Optional field/JSON key "session" groups requests into one stream (default: "default").
Live scans are not written to the history table.
Returns 429 when the server is busy - just skip that frame and send the next one.
"""
import os
import re
import threading
import time
import uuid
from collections import deque

from flask import Blueprint, current_app, jsonify, request

from detector import detect_image
from audio_utils import analyze_audio
from url_fetch import UrlError, fetch_media

live = Blueprint('live', __name__, url_prefix='/api/v1/live')

WINDOW = 10            # results kept per stream
MIN_FOR_VERDICT = 3    # results needed before a verdict is given
MAX_SESSIONS = 200
SESSION_TTL = 30 * 60
MAX_FRAME_BYTES = 8 * 1024 * 1024
THRESHOLD = {'image': 0.99, 'audio': 0.35}   # image: per-frame cut-off for 'looks fake' (see detector.FRAME_THRESHOLD)
IMAGE_FLAGGED_SHARE = 0.5                     # image verdict is FAKE when at least this share of recent frames is flagged

_sessions = {}
_sessions_lock = threading.Lock()
_slots = threading.BoundedSemaphore(2)       # at most 2 scans at once; extra frames are dropped

ALLOWED_FRAME = {'jpg', 'jpeg', 'png', 'webp'}
ALLOWED_AUDIO = {'mp3', 'wav', 'ogg', 'm4a', 'webm'}


def _err(status, code, message, **headers):
    resp = jsonify({'error': {'code': code, 'message': message}})
    resp.status_code = status
    for k, v in headers.items():
        resp.headers[k.replace('_', '-')] = v
    return resp


def _session_id(raw):
    raw = (raw or 'default').strip()
    return raw if re.fullmatch(r'[A-Za-z0-9_-]{1,64}', raw) else None


def _push(key, kind, fake_score):
    now = time.time()
    with _sessions_lock:
        for k in [k for k, v in _sessions.items() if now - v['seen'] > SESSION_TTL]:
            del _sessions[k]
        if key not in _sessions and len(_sessions) >= MAX_SESSIONS:
            oldest = min(_sessions, key=lambda k: _sessions[k]['seen'])
            del _sessions[oldest]
        s = _sessions.setdefault(key, {'scores': deque(maxlen=WINDOW), 'seen': now, 'kind': kind, 'total': 0})
        s['scores'].append(round(fake_score, 4))
        s['seen'] = now
        s['total'] += 1
        return _summary(s)


def _summary(s):
    scores = list(s['scores'])
    n = len(scores)
    avg = sum(scores) / n if n else 0.0
    if s['kind'] == 'image':
        # Compressed webcam frames raise the odd real face above the cut-off, so judge the share of flagged frames.
        share = sum(1 for x in scores if x >= THRESHOLD['image']) / n if n else 0.0
        if n < MIN_FOR_VERDICT:
            verdict = 'ANALYZING'
        else:
            verdict = 'FAKE' if share >= IMAGE_FLAGGED_SHARE else 'REAL'
        fake_conf = share if verdict == 'FAKE' else 1.0 - share
    else:
        if n < MIN_FOR_VERDICT:
            verdict = 'ANALYZING'
        else:
            verdict = 'FAKE' if avg + 1e-9 >= THRESHOLD[s['kind']] else 'REAL'   # epsilon: float averages like 0.35*3/3
        fake_conf = avg if verdict == 'FAKE' else 1.0 - avg
    return {
        'n': n, 'window': WINDOW, 'total': s['total'], 'verdict': verdict,
        'avg_fake_score': round(avg, 4),
        'confidence': round(fake_conf, 4) if n else None,
        'percent': f'{fake_conf * 100:.1f}%' if n else None,
        'history': scores,
    }


def _remove(path):
    try:
        os.remove(path)
    except OSError:
        pass


def _remove_heatmap(detection):
    url = detection.get('heatmap_url')
    if url:
        _remove(os.path.join(current_app.static_folder, url.replace('/static/', '', 1)))


@live.post('/frame')
def live_frame():
    upload_dir = current_app.config['UPLOAD_FOLDER']
    body = request.get_json(silent=True) if request.is_json else None
    session = _session_id((body or {}).get('session') if body else request.form.get('session'))
    if session is None:
        return _err(400, 'invalid_params', '"session" may only contain letters, digits, - and _ (max 64)')

    if body is not None:                                  # external snapshot URL
        try:
            path, _name, _kind = fetch_media(body.get('url'), upload_dir, hint='image', max_bytes=MAX_FRAME_BYTES)
        except UrlError as e:
            return _err(e.status, e.code, str(e))
    else:                                                 # pushed frame
        file = request.files.get('file')
        if file is None or not file.filename:
            return _err(400, 'missing_file', 'Send a "file" field with a frame, or JSON {"url": "..."}')
        ext = file.filename.rsplit('.', 1)[-1].lower() if '.' in file.filename else ''
        if ext not in ALLOWED_FRAME:
            return _err(415, 'invalid_file_type', f'Allowed frame types: {", ".join(sorted(ALLOWED_FRAME))}')
        if (request.content_length or 0) > MAX_FRAME_BYTES + 4096:
            return _err(413, 'file_too_large', 'Frames must be under 8 MB')
        path = os.path.join(upload_dir, f'{uuid.uuid4().hex}.{ext}')
        file.save(path)

    if not _slots.acquire(blocking=False):
        _remove(path)
        return _err(429, 'busy', 'Server is busy - skip this frame', Retry_After='1')
    try:
        try:
            detection = detect_image(path, live=True)
        except Exception:
            current_app.logger.exception('live frame failed')
            return _err(500, 'scan_failed', 'The detector failed to process this frame')
    finally:
        _slots.release()
        _remove(path)

    _remove_heatmap(detection)
    if detection.get('result') == 'ERROR':
        return _err(422, 'unprocessable_media', 'Could not analyze this frame')

    if detection.get('face_found') is False:
        # Nothing to judge (wall, ceiling, person out of frame): don't let it move the verdict.
        with _sessions_lock:
            existing = _sessions.get(f'{session}:image')
            summary = _summary(existing) if existing else None
        return jsonify({'session': session, 'kind': 'image', 'ts': int(time.time()),
                        'no_face': True, 'stream': summary})

    fake_score = detection.get('fake_probability')
    if fake_score is None:
        conf = detection['confidence']
        fake_score = conf if detection['result'] == 'FAKE' else 1.0 - conf
    summary = _push(f'{session}:image', 'image', fake_score)
    return jsonify({
        'session': session, 'kind': 'image', 'ts': int(time.time()),
        'result': detection['result'], 'percent': detection['percent'], 'confidence': detection['confidence'],
        'fake_score': round(fake_score, 4),
        'details': {k: detection.get(k) for k in ('eye_analysis', 'skin_analysis', 'face_geometry', 'frequency')},
        'scores': detection.get('scores'),
        'stream': summary,
    })


@live.post('/audio')
def live_audio():
    session = _session_id(request.form.get('session'))
    if session is None:
        return _err(400, 'invalid_params', '"session" may only contain letters, digits, - and _ (max 64)')
    file = request.files.get('file')
    if file is None or not file.filename:
        return _err(400, 'missing_file', 'Send an audio chunk in the "file" field')
    ext = file.filename.rsplit('.', 1)[-1].lower() if '.' in file.filename else ''
    if ext not in ALLOWED_AUDIO:
        return _err(415, 'invalid_file_type', f'Allowed audio types: {", ".join(sorted(ALLOWED_AUDIO))}')
    if (request.content_length or 0) > MAX_FRAME_BYTES + 4096:
        return _err(413, 'file_too_large', 'Audio chunks must be under 8 MB')

    path = os.path.join(current_app.config['UPLOAD_FOLDER'], f'{uuid.uuid4().hex}.{ext}')
    file.save(path)
    if not _slots.acquire(blocking=False):
        _remove(path)
        return _err(429, 'busy', 'Server is busy - skip this chunk', Retry_After='1')
    try:
        try:
            detection = analyze_audio(path)
        except Exception:
            current_app.logger.exception('live audio failed')
            return _err(500, 'scan_failed', 'The detector failed to process this chunk')
    finally:
        _slots.release()
        _remove(path)
        _remove(os.path.splitext(path)[0] + '.wav')   # converted copy made by analyze_audio

    if detection.get('result') == 'ERROR':
        return _err(422, 'unprocessable_media', 'Could not analyze this audio chunk')

    fake_score = detection.get('fake_score')
    if fake_score is None:
        c = detection['confidence']
        fake_score = c if detection['result'] == 'FAKE' else 1.0 - c
    summary = _push(f'{session}:audio', 'audio', fake_score)
    return jsonify({
        'session': session, 'kind': 'audio', 'ts': int(time.time()),
        'result': detection['result'], 'percent': detection['percent'], 'confidence': detection['confidence'],
        'fake_score': round(fake_score, 4),
        'details': {k: detection.get(k) for k in ('flatness', 'zcr', 'mfcc', 'pitch')},
        'stream': summary,
    })


@live.get('/session/<sid>')
def session_state(sid):
    kind = request.args.get('kind', 'image')
    if kind not in THRESHOLD or _session_id(sid) is None:
        return _err(400, 'invalid_params', 'Bad session id or kind (image|audio)')
    with _sessions_lock:
        s = _sessions.get(f'{sid}:{kind}')
        if s is None:
            return _err(404, 'not_found', 'No such session')
        return jsonify({'session': sid, 'kind': kind, 'stream': _summary(s)})


@live.delete('/session/<sid>')
def session_reset(sid):
    kind = request.args.get('kind', 'image')
    if kind not in THRESHOLD or _session_id(sid) is None:
        return _err(400, 'invalid_params', 'Bad session id or kind (image|audio)')
    with _sessions_lock:
        existed = _sessions.pop(f'{sid}:{kind}', None) is not None
    return ('', 204) if existed else _err(404, 'not_found', 'No such session')

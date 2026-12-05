import io

import live
from conftest import STATE


def frame(client, session='t1', name='f.jpg'):
    return client.post('/api/v1/live/frame', data={'file': (io.BytesIO(b'x'), name), 'session': session},
                       content_type='multipart/form-data')


def audio(client, session='a1'):
    return client.post('/api/v1/live/audio', data={'file': (io.BytesIO(b'x'), 'c.webm'), 'session': session},
                       content_type='multipart/form-data')


def test_verdict_waits_for_three_samples(client):
    verdicts = [frame(client).get_json()['stream']['verdict'] for _ in range(3)]
    assert verdicts == ['ANALYZING', 'ANALYZING', 'REAL']


def test_one_odd_frame_does_not_flip_verdict(client):
    for _ in range(4):
        frame(client)
    STATE['image'] = {'result': 'FAKE', 'confidence': 0.995, 'percent': '99.5%', 'fake_probability': 0.995}
    s = frame(client).get_json()['stream']
    assert s['verdict'] == 'REAL'          # 1 flagged frame of 5 -> below the 50% share


def test_sustained_fakes_flip_verdict(client):
    STATE['image'] = {'result': 'FAKE', 'confidence': 0.995, 'percent': '99.5%', 'fake_probability': 0.995}
    last = None
    for _ in range(4):
        last = frame(client).get_json()['stream']
    assert last['verdict'] == 'FAKE'


def test_window_is_capped(client):
    for _ in range(15):
        s = frame(client).get_json()['stream']
    assert s['n'] == live.WINDOW and s['total'] == 15


def test_sessions_are_independent(client):
    for _ in range(3):
        frame(client, 'one')
    assert frame(client, 'two').get_json()['stream']['n'] == 1


def test_audio_threshold_boundary_is_fake(client):
    # exactly at the 0.35 cut-off must count as FAKE (float-safe comparison)
    STATE['audio'] = {'result': 'FAKE', 'confidence': 0.35, 'percent': '35.0%', 'fake_score': 0.35}
    last = None
    for _ in range(3):
        last = audio(client).get_json()['stream']
    assert last['verdict'] == 'FAKE'


def test_bad_session_id_rejected(client):
    r = frame(client, session='bad id!')
    assert r.status_code == 400


def test_bad_frame_type_rejected(client):
    assert frame(client, name='f.gif').status_code == 415


def test_busy_server_returns_429(client):
    held = [live._slots.acquire(blocking=False) for _ in range(2)]
    try:
        r = frame(client)
        assert r.status_code == 429
        assert r.get_json()['error']['code'] == 'busy'
    finally:
        for ok in held:
            if ok:
                live._slots.release()


def test_session_state_and_reset(client):
    frame(client, 's9')
    got = client.get('/api/v1/live/session/s9?kind=image')
    assert got.status_code == 200 and got.get_json()['stream']['n'] == 1
    assert client.delete('/api/v1/live/session/s9?kind=image').status_code == 204
    assert client.get('/api/v1/live/session/s9?kind=image').status_code == 404


def test_snapshot_url_to_private_host_blocked(client):
    r = client.post('/api/v1/live/frame', json={'url': 'http://127.0.0.1/cam.jpg', 'session': 'x'})
    assert r.status_code == 400
    assert r.get_json()['error']['code'] == 'blocked_host'


def test_live_frames_use_live_mode(client):
    frame(client)
    assert ('image', {'live': True}) in STATE['calls']


def test_no_face_frames_do_not_move_the_verdict(client):
    for _ in range(3):
        frame(client, 'nf')
    STATE['image'] = {'result': 'FAKE', 'confidence': 0.99, 'percent': '99.0%', 'face_found': False, 'fake_probability': None}
    for _ in range(5):
        r = frame(client, 'nf').get_json()
        assert r['no_face'] is True
        assert r['stream']['verdict'] == 'REAL' and r['stream']['n'] == 3


def test_no_face_before_any_sample(client):
    STATE['image'] = {'result': 'REAL', 'confidence': 0.5, 'percent': '50.0%', 'face_found': False}
    r = frame(client, 'fresh').get_json()
    assert r['no_face'] is True and r['stream'] is None


def test_frames_below_the_cutoff_are_not_flagged(client):
    # a face that scores 0.9 on every frame is not "flagged" (cut-off is 0.99), so the verdict stays REAL
    STATE['image'] = {'result': 'REAL', 'confidence': 0.1, 'percent': '10.0%', 'fake_probability': 0.9}
    last = None
    for _ in range(5):
        last = frame(client, 'sub').get_json()['stream']
    assert last['verdict'] == 'REAL'


def test_verdict_flips_at_half_flagged(client):
    for p in (0.995, 0.995, 0.995, 0.1, 0.1, 0.1):          # 3 of 6 flagged = 50% -> FAKE
        STATE['image'] = {'result': 'FAKE' if p > .9 else 'REAL', 'confidence': 0.9, 'percent': '90.0%', 'fake_probability': p}
        last = frame(client, 'half').get_json()['stream']
    assert last['verdict'] == 'FAKE' and last['percent'] == '50.0%'

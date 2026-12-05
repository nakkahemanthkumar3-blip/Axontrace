"""Test setup.

The real detectors need torch, OpenCV, librosa and the model weights. The API,
live-session and URL-fetch logic does not, so the tests replace the three
detector modules with small controllable stand-ins. That keeps CI fast
(Flask + requests + pytest only) and deterministic.
"""
import os
import sys
import tempfile
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# What each stand-in detector returns next. Tests change these.
STATE = {
    'image': {'result': 'REAL', 'confidence': 0.9, 'percent': '90.0%', 'fake_probability': 0.1},
    'video': {'result': 'FAKE', 'confidence': 0.8, 'percent': '80.0%', 'frames': [], 'frames_fake': 4, 'frames_total': 5},
    'audio': {'result': 'REAL', 'confidence': 0.7, 'percent': '70.0%', 'fake_score': 0.3},
    'raise': None,
}


def _make(kind):
    def fn(_path, **kwargs):
        STATE.setdefault('calls', []).append((kind, kwargs))
        if STATE['raise'] == kind:
            raise RuntimeError('boom')
        return dict(STATE[kind])
    return fn


def _stub(name, **attrs):
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod


_stub('detector', detect_image=_make('image'))
_stub('video_utils', detect_video=_make('video'))
_stub('audio_utils', analyze_audio=_make('audio'))

# Use a throwaway directory so uploads/ and the sqlite file never touch the repo.
_WORKDIR = tempfile.mkdtemp(prefix='axontrace-test-')
_CWD = os.getcwd()

import database  # noqa: E402

database.DB_PATH = os.path.join(_WORKDIR, 'test.db')
os.chdir(_WORKDIR)                      # app.py creates relative dirs at import time
try:
    import app as app_module  # noqa: E402  (must come after the stubs)
finally:
    os.chdir(_CWD)                      # restore, or pytest loses track of the test paths
app_module.app.config['UPLOAD_FOLDER'] = os.path.join(_WORKDIR, 'uploads')
os.makedirs(app_module.app.config['UPLOAD_FOLDER'], exist_ok=True)


@pytest.fixture()
def client():
    app_module.app.config['TESTING'] = True
    return app_module.app.test_client()


@pytest.fixture(autouse=True)
def reset_state():
    import live
    STATE['raise'] = None
    STATE['calls'] = []
    STATE['image'] = {'result': 'REAL', 'confidence': 0.9, 'percent': '90.0%', 'fake_probability': 0.1}
    STATE['video'] = {'result': 'FAKE', 'confidence': 0.8, 'percent': '80.0%', 'frames': [], 'frames_fake': 4, 'frames_total': 5}
    STATE['audio'] = {'result': 'REAL', 'confidence': 0.7, 'percent': '70.0%', 'fake_score': 0.3}
    live._sessions.clear()
    yield

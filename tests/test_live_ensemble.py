import numpy as np

import live_ensemble as le

REAL = np.linspace(0.0, 1.0, 101)


def test_threshold_lands_on_the_app_cutoff():
    # a frame exactly at the 90th percentile of real scores must sit on the 0.99 cut-off, not above it
    thr = 0.90
    just_below = le.calibrated_score(0.89, 0.0, REAL, REAL, thr)
    above = le.calibrated_score(0.95, 0.0, REAL, REAL, thr)
    assert just_below < 0.99 <= above


def test_higher_of_the_two_detectors_decides():
    low = le.calibrated_score(0.2, 0.2, REAL, REAL, 0.9)
    only_head_high = le.calibrated_score(0.2, 0.99, REAL, REAL, 0.9)
    only_vit_high = le.calibrated_score(0.99, 0.2, REAL, REAL, 0.9)
    assert only_head_high >= 0.99 and only_vit_high >= 0.99 and low < 0.99


def test_score_is_monotonic():
    xs = [le.calibrated_score(p, 0.1, REAL, REAL, 0.9) for p in np.linspace(0, 1, 30)]
    assert all(a <= b + 1e-12 for a, b in zip(xs, xs[1:]))


def test_off_when_file_missing(monkeypatch):
    monkeypatch.setattr(le, 'ENSEMBLE_PATH', '/no/such/file.npz')
    assert le.judge_frame('x.jpg', 0.5) is None


def test_can_be_switched_off(monkeypatch, tmp_path):
    f = tmp_path / 'e.npz'
    f.write_bytes(b'x')
    monkeypatch.setattr(le, 'ENSEMBLE_PATH', str(f))
    monkeypatch.setenv('USE_LIVE_ENSEMBLE', '0')
    assert le.enabled() is False

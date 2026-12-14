import live_head


def test_head_is_off_by_default(monkeypatch):
    monkeypatch.delenv('USE_LIVE_HEAD', raising=False)
    assert live_head.enabled() is False
    assert live_head.head_probability('nope.jpg') is None


def test_missing_file_means_off(monkeypatch):
    monkeypatch.setenv('USE_LIVE_HEAD', '1')
    monkeypatch.setattr(live_head, 'HEAD_PATH', '/no/such/file.npz')
    assert live_head.head_probability('x.jpg') is None

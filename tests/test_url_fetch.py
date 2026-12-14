import pytest

import url_fetch
from url_fetch import UrlError, fetch_media


class FakeResp:
    def __init__(self, status=200, headers=None, body=b'data'):
        self.status_code, self.headers, self._body = status, headers or {}, body

    def iter_content(self, _n):
        yield self._body

    def close(self):
        pass


@pytest.mark.parametrize('url', ['http://127.0.0.1/a.jpg', 'http://10.0.0.5/a.jpg',
                                 'http://169.254.169.254/latest/meta-data', 'http://[::1]/a.jpg',
                                 'http://0.0.0.0/a.jpg'])
def test_private_and_local_addresses_blocked(url, tmp_path):
    with pytest.raises(UrlError) as e:
        fetch_media(url, str(tmp_path))
    assert e.value.code == 'blocked_host'


@pytest.mark.parametrize('url', ['ftp://example.com/a.jpg', 'file:///etc/passwd', 'not a url', ''])
def test_bad_schemes_rejected(url, tmp_path):
    with pytest.raises(UrlError) as e:
        fetch_media(url, str(tmp_path))
    assert e.value.status == 400


def test_downloads_and_classifies(monkeypatch, tmp_path):
    monkeypatch.setattr(url_fetch, '_validate', lambda u: url_fetch.urlparse(u))
    monkeypatch.setattr(url_fetch.requests, 'get',
                        lambda *a, **k: FakeResp(headers={'Content-Type': 'image/png'}))
    path, name, kind = fetch_media('https://example.com/pic', str(tmp_path))
    assert kind == 'image' and name.endswith('.png') and path.endswith('.png')


def test_redirect_to_private_host_is_blocked(monkeypatch, tmp_path):
    # first hop is "public", it redirects to loopback - the second hop must be re-validated
    real = url_fetch._validate

    def fake_validate(u):
        return url_fetch.urlparse(u) if 'public.example' in u else real(u)

    monkeypatch.setattr(url_fetch, '_validate', fake_validate)
    monkeypatch.setattr(url_fetch.requests, 'get',
                        lambda *a, **k: FakeResp(302, {'Location': 'http://127.0.0.1/secret.jpg'}))
    with pytest.raises(UrlError) as e:
        fetch_media('https://public.example/x.jpg', str(tmp_path))
    assert e.value.code == 'blocked_host'


def test_oversize_download_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(url_fetch, '_validate', lambda u: url_fetch.urlparse(u))
    monkeypatch.setattr(url_fetch.requests, 'get',
                        lambda *a, **k: FakeResp(headers={'Content-Type': 'image/png'}, body=b'x' * 100))
    with pytest.raises(UrlError) as e:
        fetch_media('https://example.com/a.png', str(tmp_path), max_bytes=10)
    assert e.value.status == 413
    assert list(tmp_path.iterdir()) == []      # partial file cleaned up


def test_type_hint_mismatch(monkeypatch, tmp_path):
    monkeypatch.setattr(url_fetch, '_validate', lambda u: url_fetch.urlparse(u))
    monkeypatch.setattr(url_fetch.requests, 'get',
                        lambda *a, **k: FakeResp(headers={'Content-Type': 'video/mp4'}))
    with pytest.raises(UrlError) as e:
        fetch_media('https://example.com/a.mp4', str(tmp_path), hint='image')
    assert e.value.status == 415


def test_video_page_uses_the_downloader(monkeypatch, tmp_path):
    import url_fetch
    import video_site
    f = tmp_path / 'clip.mp4'
    f.write_bytes(b'x')
    monkeypatch.setattr(video_site, 'download_clip', lambda url, d, m: (str(f), 'Clip.mp4'))
    assert url_fetch.fetch_media('https://www.youtube.com/shorts/abc', str(tmp_path)) == (str(f), 'Clip.mp4', 'video')


def test_video_page_failure_is_a_clean_error(monkeypatch, tmp_path):
    import pytest
    import url_fetch
    import video_site

    def boom(*a):
        raise video_site.VideoSiteError('blocked')
    monkeypatch.setattr(video_site, 'download_clip', boom)
    with pytest.raises(url_fetch.UrlError) as e:
        url_fetch.fetch_media('https://youtu.be/abc', str(tmp_path))
    assert e.value.status == 502 and e.value.code == 'video_site_failed'


def test_video_page_not_accepted_as_image(tmp_path):
    import pytest
    import url_fetch
    with pytest.raises(url_fetch.UrlError) as e:
        url_fetch.fetch_media('https://www.youtube.com/shorts/abc', str(tmp_path), hint='image')
    assert e.value.status == 415

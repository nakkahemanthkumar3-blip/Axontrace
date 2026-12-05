import io

from conftest import STATE


def upload(client, path, name, data=b'x'):
    return client.post(path, data={'file': (io.BytesIO(data), name)}, content_type='multipart/form-data')


def test_health(client):
    r = client.get('/api/v1/health')
    assert r.status_code == 200
    assert r.get_json()['status'] == 'ok'


def test_scan_image_returns_201_with_location(client):
    r = upload(client, '/api/v1/scans/image', 'face.jpg')
    assert r.status_code == 201
    body = r.get_json()
    assert body['result'] == 'REAL' and body['file_type'] == 'image'
    assert r.headers['Location'] == f"/api/v1/scans/{body['id']}"


def test_scan_video_and_audio(client):
    v = upload(client, '/api/v1/scans/video', 'clip.mp4').get_json()
    a = upload(client, '/api/v1/scans/audio', 'voice.wav').get_json()
    assert v['details']['frames_fake'] == 4
    assert a['file_type'] == 'audio'


def test_missing_file_is_400(client):
    r = client.post('/api/v1/scans/image', data={}, content_type='multipart/form-data')
    assert r.status_code == 400
    assert r.get_json()['error']['code'] == 'missing_file'


def test_wrong_extension_is_415(client):
    r = upload(client, '/api/v1/scans/image', 'notes.txt')
    assert r.status_code == 415
    assert r.get_json()['error']['code'] == 'invalid_file_type'


def test_unreadable_media_is_422(client):
    STATE['image'] = {'result': 'ERROR'}
    r = upload(client, '/api/v1/scans/image', 'broken.jpg')
    assert r.status_code == 422


def test_detector_crash_is_500_json(client):
    STATE['raise'] = 'image'
    r = upload(client, '/api/v1/scans/image', 'face.jpg')
    assert r.status_code == 500
    assert r.get_json()['error']['code'] == 'scan_failed'


def test_history_crud(client):
    sid = upload(client, '/api/v1/scans/image', 'a.jpg').get_json()['id']
    assert client.get(f'/api/v1/scans/{sid}').status_code == 200
    listing = client.get('/api/v1/scans?type=image&limit=5').get_json()
    assert any(i['id'] == sid for i in listing['items'])
    assert client.delete(f'/api/v1/scans/{sid}').status_code == 204
    assert client.get(f'/api/v1/scans/{sid}').status_code == 404
    assert client.delete(f'/api/v1/scans/{sid}').status_code == 404


def test_list_validates_params(client):
    assert client.get('/api/v1/scans?limit=abc').status_code == 400
    assert client.get('/api/v1/scans?type=pdf').status_code == 400


def test_unknown_api_path_is_json_404(client):
    r = client.get('/api/v1/nope')
    assert r.status_code == 404
    assert r.get_json()['error']['code'] == 'not_found'


def test_method_not_allowed_is_json(client):
    r = client.put('/api/v1/health')
    assert r.status_code == 405
    assert r.get_json()['error']['code'] == 'method_not_allowed'


def test_html_404_stays_html(client):
    r = client.get('/does-not-exist')
    assert r.status_code == 404
    assert r.get_json(silent=True) is None


def test_pages_render(client):
    for path in ('/', '/image', '/video', '/audio', '/live', '/history'):
        assert client.get(path).status_code == 200, path

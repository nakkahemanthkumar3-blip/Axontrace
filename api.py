"""REST API for AxonTrace (mounted at /api/v1).

Endpoints
---------
GET    /api/v1/health
POST   /api/v1/scans/url      JSON {"url": "...", "type": optional}
POST   /api/v1/scans/image    multipart field "file"
POST   /api/v1/scans/video    multipart field "file"
POST   /api/v1/scans/audio    multipart field "file"
GET    /api/v1/scans          ?limit=&offset=&type=&result=
GET    /api/v1/scans/<id>
DELETE /api/v1/scans/<id>

All responses are JSON. Errors look like:
    {"error": {"code": "invalid_file_type", "message": "..."}}
"""
import os
import uuid

from flask import Blueprint, current_app, jsonify, request
from werkzeug.utils import secure_filename

from detector import detect_image
from video_utils import detect_video
from audio_utils import analyze_audio
from url_fetch import UrlError, fetch_media
from link_checker import check_link
from database import (
    save_scan_returning_id, query_scans, get_scan, delete_scan,
)

api = Blueprint('api', __name__, url_prefix='/api/v1')

ALLOWED = {
    'image': {'jpg', 'jpeg', 'png', 'webp'},
    'video': {'mp4', 'avi', 'mov'},
    'audio': {'mp3', 'wav', 'ogg', 'm4a', 'webm'},
}


def error(status, code, message):
    return jsonify({'error': {'code': code, 'message': message}}), status


# Blueprint-level handlers don't see unknown URLs, so register app-wide
# handlers and only answer in JSON for /api/ paths (HTML pages keep Flask's default).
@api.app_errorhandler(404)
def _not_found(e):
    if request.path.startswith('/api/'):
        return error(404, 'not_found', 'Resource not found')
    return e


@api.app_errorhandler(405)
def _method_not_allowed(e):
    if request.path.startswith('/api/'):
        return error(405, 'method_not_allowed', 'Method not allowed on this endpoint')
    return e


@api.app_errorhandler(413)
def _too_large(e):
    if request.path.startswith('/api/'):
        return error(413, 'file_too_large', 'File exceeds the 100 MB upload limit')
    return e


def _extension(filename):
    return filename.rsplit('.', 1)[1].lower() if '.' in filename else ''


def _finish_scan(kind, detect_fn, build_payload, save_path, original_name):
    """Run the detector on a saved file, store the result, build the response."""
    try:
        detection = detect_fn(save_path)
    except Exception:
        current_app.logger.exception('%s scan failed', kind)
        return error(500, 'scan_failed', 'The detector failed to process this file')
    finally:
        try:
            os.remove(save_path)
        except OSError:
            pass

    if detection.get('result') == 'ERROR':
        return error(422, 'unprocessable_media',
                     detection.get('reason') or f'Could not analyze this {kind} file (unreadable or unsupported content)')

    scan_id = save_scan_returning_id(original_name, kind, detection['result'], detection['confidence'])
    body = {
        'id':         scan_id,
        'filename':   original_name,
        'file_type':  kind,
        'result':     detection['result'],
        'percent':    detection['percent'],
        'confidence': detection['confidence'],
        'details':    build_payload(detection),
    }
    resp = jsonify(body)
    resp.status_code = 201
    resp.headers['Location'] = f'/api/v1/scans/{scan_id}'
    return resp


def _run_scan(kind, detect_fn, build_payload):
    """Upload -> detect -> store -> respond."""
    file = request.files.get('file')
    if file is None or not file.filename:
        return error(400, 'missing_file', 'Send the file as multipart/form-data in the "file" field')

    ext = _extension(file.filename)
    if ext not in ALLOWED[kind]:
        return error(415, 'invalid_file_type',
                     f'Allowed {kind} types: {", ".join(sorted(ALLOWED[kind]))}')

    original_name = secure_filename(file.filename) or f'upload.{ext}'
    # Unique on-disk name so concurrent requests never overwrite each other.
    save_path = os.path.join(current_app.config['UPLOAD_FOLDER'], f'{uuid.uuid4().hex}.{ext}')
    file.save(save_path)
    return _finish_scan(kind, detect_fn, build_payload, save_path, original_name)


@api.get('/health')
def health():
    return jsonify({'status': 'ok', 'service': 'axontrace', 'version': 'v1'})


@api.post('/scans/image')
def scan_image():
    return _run_scan('image', *KINDS['image'])


@api.post('/scans/video')
def scan_video():
    return _run_scan('video', *KINDS['video'])


@api.post('/scans/audio')
def scan_audio():
    return _run_scan('audio', *KINDS['audio'])


def _image_payload(d):
    return {k: d.get(k) for k in (
        'eye_analysis', 'skin_analysis', 'face_geometry', 'frequency',
        'model_score', 'biometric_score', 'face_used')}


def _video_payload(d):
    return {
        'frames':       d.get('frames', []),
        'frames_fake':  d.get('frames_fake', 0),
        'frames_total': d.get('frames_total', 0),
        'audio_path':   d.get('audio_path'),
    }


def _audio_payload(d):
    return {k: d.get(k) for k in ('flatness', 'zcr', 'mfcc', 'pitch')}


KINDS = {
    'image': (detect_image, _image_payload),
    'video': (detect_video, _video_payload),
    'audio': (analyze_audio, _audio_payload),
}


@api.post('/scans/url')
def scan_url():
    """Scan media hosted elsewhere. JSON body: {"url": "https://...", "type": "image|video|audio" (optional)}"""
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return error(400, 'invalid_params', 'Send a JSON body like {"url": "https://example.com/photo.jpg"}')
    try:
        path, name, kind = fetch_media(body.get('url'), current_app.config['UPLOAD_FOLDER'], hint=body.get('type'))
    except UrlError as e:
        return error(e.status, e.code, str(e))
    detect_fn, build_payload = KINDS[kind]
    return _finish_scan(kind, detect_fn, build_payload, path, secure_filename(name) or f'remote.{kind}')


@api.post('/scans/link')
def scan_link():
    """Check whether a web link looks like phishing or spam. JSON body: {"url": "https://example.com/login"}.
    It judges the address only (the page is never opened) and is not saved to history."""
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return error(400, 'invalid_params', 'Send a JSON body like {"url": "https://example.com"}')
    try:
        return jsonify(check_link(body.get('url')))
    except ValueError as e:
        return error(422, 'invalid_url', str(e))


@api.get('/scans')
def list_scans():
    try:
        limit = min(max(int(request.args.get('limit', 20)), 1), 100)
        offset = max(int(request.args.get('offset', 0)), 0)
    except ValueError:
        return error(400, 'invalid_params', '"limit" and "offset" must be integers')

    file_type = request.args.get('type')
    if file_type and file_type not in ALLOWED:
        return error(400, 'invalid_params', '"type" must be one of: image, video, audio')

    items, total = query_scans(limit, offset, file_type, request.args.get('result'))
    return jsonify({'total': total, 'limit': limit, 'offset': offset, 'items': items})


@api.get('/scans/<int:scan_id>')
def read_scan(scan_id):
    scan = get_scan(scan_id)
    if scan is None:
        return error(404, 'not_found', f'Scan {scan_id} does not exist')
    return jsonify(scan)


@api.delete('/scans/<int:scan_id>')
def remove_scan(scan_id):
    if not delete_scan(scan_id):
        return error(404, 'not_found', f'Scan {scan_id} does not exist')
    return '', 204

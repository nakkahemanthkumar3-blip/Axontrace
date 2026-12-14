"""Safely download media from an external URL (used by /scans/url and /live/frame).

Protections
-----------
* http/https only
* the host must resolve to a public address (no localhost, private LAN, link-local
  or cloud-metadata addresses) - set ALLOW_PRIVATE_URLS=1 to disable this for local tests
* redirects are followed manually (max 4) and every hop is re-validated
* hard download size and time limits
"""
import ipaddress
import os
import socket
import time
import uuid
from urllib.parse import urljoin, urlparse

import requests

MAX_BYTES = 100 * 1024 * 1024
MAX_REDIRECTS = 4
TOTAL_TIMEOUT = 60  # seconds for the whole download

ALLOWED = {
    'image': {'jpg', 'jpeg', 'png', 'webp'},
    'video': {'mp4', 'avi', 'mov'},
    'audio': {'mp3', 'wav', 'ogg', 'm4a', 'webm'},
}

CONTENT_TYPES = {
    'image/jpeg': ('image', 'jpg'), 'image/jpg': ('image', 'jpg'),
    'image/png': ('image', 'png'), 'image/webp': ('image', 'webp'),
    'video/mp4': ('video', 'mp4'), 'video/quicktime': ('video', 'mov'),
    'video/x-msvideo': ('video', 'avi'),
    'audio/mpeg': ('audio', 'mp3'), 'audio/mp3': ('audio', 'mp3'),
    'audio/wav': ('audio', 'wav'), 'audio/x-wav': ('audio', 'wav'), 'audio/wave': ('audio', 'wav'),
    'audio/ogg': ('audio', 'ogg'), 'audio/webm': ('audio', 'webm'),
    'audio/mp4': ('audio', 'm4a'), 'audio/x-m4a': ('audio', 'm4a'), 'audio/aac': ('audio', 'm4a'),
}


class UrlError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code = status, code


def _allow_private():
    return os.environ.get('ALLOW_PRIVATE_URLS') == '1'


PAGE_HOSTS = ('youtube.com', 'youtu.be', 'instagram.com', 'facebook.com', 'fb.watch', 'tiktok.com', 'twitter.com', 'x.com')


def is_page_host(url):
    host = (urlparse(url).hostname or '').lower()
    return any(host == h or host.endswith('.' + h) for h in PAGE_HOSTS)


def _validate(url):
    parsed = urlparse(url)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname:
        raise UrlError(400, 'invalid_url', 'URL must start with http:// or https://')
    if _allow_private():
        return parsed
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or (443 if parsed.scheme == 'https' else 80),
                                   proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        raise UrlError(400, 'unresolvable_host', f'Could not resolve host "{parsed.hostname}"')
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if getattr(ip, 'ipv4_mapped', None):
            ip = ip.ipv4_mapped
        if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
                or ip.is_multicast or ip.is_unspecified):
            raise UrlError(400, 'blocked_host', 'That address is not a public internet host')
    return parsed


def _classify(content_type, path, hint):
    """Return (kind, ext) from the response Content-Type, falling back to the URL extension."""
    ctype = (content_type or '').split(';')[0].strip().lower()
    if ctype in CONTENT_TYPES:
        kind, ext = CONTENT_TYPES[ctype]
    else:
        ext = os.path.splitext(path)[1].lstrip('.').lower()
        kind = next((k for k, exts in ALLOWED.items() if ext in exts), None)
        if kind is None:
            if ctype in ('text/html', 'application/xhtml+xml'):
                raise UrlError(415, 'not_a_media_file', 'That link is a web page, not a media file. '
                               'Paste a direct link that ends in .jpg, .png, .mp4, .webm, .mp3 or .wav')
            raise UrlError(415, 'unsupported_media', 'The URL does not point to a supported image, video or audio file')
    if hint and hint != kind:
        raise UrlError(415, 'unsupported_media', f'Expected {hint} but the URL serves {kind}')
    return kind, ext


def fetch_media(url, dest_dir, hint=None, max_bytes=MAX_BYTES):
    """Download `url` into dest_dir. Returns (path, display_name, kind)."""
    if not isinstance(url, str) or not url.strip():
        raise UrlError(400, 'invalid_url', 'Provide a "url"')
    url = url.strip()
    if hint is not None and hint not in ALLOWED:
        raise UrlError(400, 'invalid_params', '"type" must be one of: image, video, audio')

    if is_page_host(url):
        if hint not in (None, 'video'):
            raise UrlError(415, 'not_a_media_file', f'Expected {hint}, but that link is a video page')
        from video_site import VideoSiteError, download_clip
        if urlparse(url).scheme not in ('http', 'https'):
            raise UrlError(400, 'invalid_url', 'URL must start with http:// or https://')
        try:
            path, name = download_clip(url, dest_dir, max_bytes)
        except VideoSiteError as e:
            raise UrlError(502, 'video_site_failed', str(e))
        return path, name, 'video'

    deadline = time.monotonic() + TOTAL_TIMEOUT
    resp = None
    try:
        for _ in range(MAX_REDIRECTS + 1):
            parsed = _validate(url)
            try:
                resp = requests.get(url, stream=True, allow_redirects=False, timeout=(5, 15),
                                    headers={'User-Agent': 'AxonTrace/1.0 (+media-scan)'})
            except requests.RequestException:
                raise UrlError(502, 'fetch_failed', 'Could not download that URL')
            if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get('Location'):
                url = urljoin(url, resp.headers['Location'])
                resp.close()
                continue
            break
        else:
            raise UrlError(502, 'too_many_redirects', 'Too many redirects')

        if resp.status_code != 200:
            raise UrlError(502, 'fetch_failed', f'The remote server answered HTTP {resp.status_code}')
        kind, ext = _classify(resp.headers.get('Content-Type'), parsed.path, hint)
        declared = resp.headers.get('Content-Length')
        if declared and declared.isdigit() and int(declared) > max_bytes:
            raise UrlError(413, 'file_too_large', 'Remote file is larger than the 100 MB limit')

        os.makedirs(dest_dir, exist_ok=True)
        path = os.path.join(dest_dir, f'{uuid.uuid4().hex}.{ext}')
        size = 0
        try:
            with open(path, 'wb') as fh:
                for chunk in resp.iter_content(64 * 1024):
                    size += len(chunk)
                    if size > max_bytes:
                        raise UrlError(413, 'file_too_large', 'Remote file is larger than the 100 MB limit')
                    if time.monotonic() > deadline:
                        raise UrlError(504, 'fetch_timeout', 'Download took too long')
                    fh.write(chunk)
        except requests.RequestException:
            _silent_remove(path)
            raise UrlError(502, 'fetch_failed', 'The download was interrupted')
        except UrlError:
            _silent_remove(path)
            raise
        if size == 0:
            _silent_remove(path)
            raise UrlError(502, 'fetch_failed', 'The remote file was empty')

        name = os.path.basename(parsed.path) or f'remote.{ext}'
        if '.' not in name:
            name = f'{name}.{ext}'
        return path, name[:120], kind
    finally:
        if resp is not None:
            resp.close()


def _silent_remove(path):
    try:
        os.remove(path)
    except OSError:
        pass

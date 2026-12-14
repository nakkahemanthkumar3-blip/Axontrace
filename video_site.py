"""Download a short clip from a video web page (YouTube, Instagram, TikTok ...) with yt-dlp.

Only the hosts in url_fetch.PAGE_HOSTS reach this code, so the server never hands an arbitrary
address to yt-dlp. Limits: one video (no playlists), at most 5 minutes, at most 480p, at most 100 MB.
These sites often refuse requests from cloud servers ("sign in to confirm you're not a bot"); when that
happens the caller gets a clear 502 message instead of a crash.
"""
import glob
import os
import uuid

MAX_SECONDS = 300
MAX_HEIGHT = 480


class VideoSiteError(Exception):
    pass


def download_clip(url, dest_dir, max_bytes):
    try:
        import yt_dlp
    except ImportError:
        raise VideoSiteError('Video-site links are not enabled on this server')
    os.makedirs(dest_dir, exist_ok=True)
    stem = uuid.uuid4().hex
    opts = {
        'format': f'best[height<={MAX_HEIGHT}][ext=mp4]/best[height<={MAX_HEIGHT}]/worst',
        'outtmpl': os.path.join(dest_dir, stem + '.%(ext)s'),
        'noplaylist': True, 'quiet': True, 'no_warnings': True,
        'max_filesize': max_bytes, 'socket_timeout': 15, 'retries': 1,
        'match_filter': yt_dlp.utils.match_filter_func(f'duration <= {MAX_SECONDS}'),
        'merge_output_format': 'mp4',
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
    except Exception as e:                                   # yt-dlp raises many types
        msg = str(e).lower()
        if 'bot' in msg or 'sign in' in msg or '429' in msg or 'login' in msg:
            raise VideoSiteError('That site refused the request from this server (it blocks cloud servers). '
                                 'Download the clip yourself and upload it, or paste a direct .mp4 link')
        raise VideoSiteError('Could not download that video (private, too long, or blocked)')
    files = glob.glob(os.path.join(dest_dir, stem + '.*'))
    if not files:
        raise VideoSiteError(f'The video is longer than {MAX_SECONDS // 60} minutes or larger than the size limit')
    path = max(files, key=os.path.getsize)
    for f in files:
        if f != path:
            try:
                os.remove(f)
            except OSError:
                pass
    title = (info or {}).get('title') or 'video'
    return path, f'{title[:100]}.mp4'

"""Manual check: can this machine download a short YouTube clip through video_site.download_clip?"""
import os
import sys
import tempfile

import video_site

url = os.environ.get('CHECK_URL') or 'https://www.youtube.com/shorts/2MEER07cmsk'
try:
    path, name = video_site.download_clip(url, tempfile.mkdtemp(), 100 * 1024 * 1024)
    print('OK', name, os.path.getsize(path), 'bytes')
except video_site.VideoSiteError as e:
    print('FAILED:', e)
    sys.exit(1)

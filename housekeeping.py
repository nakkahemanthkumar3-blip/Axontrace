"""Keep generated files from piling up.

Scans create heatmaps and extracted-audio files named with a random 32-hex id.
Delete those once they are older than an hour. Files with other names (for example
sample audio tracked in the repo) are never touched.
"""
import os
import re
import threading
import time

_UUID_NAME = re.compile(r'(^|_)[0-9a-f]{32}(\.|$)')
_lock = threading.Lock()
_last_run = 0.0


def cleanup_static(static_folder, max_age=3600, every=300):
    global _last_run
    now = time.time()
    if now - _last_run < every or not _lock.acquire(blocking=False):
        return
    try:
        _last_run = now
        for sub in ('heatmaps', 'audio'):
            folder = os.path.join(static_folder, sub)
            try:
                names = os.listdir(folder)
            except OSError:
                continue
            for name in names:
                if not _UUID_NAME.search(name):
                    continue
                path = os.path.join(folder, name)
                try:
                    if now - os.path.getmtime(path) > max_age:
                        os.remove(path)
                except OSError:
                    pass
    finally:
        _lock.release()

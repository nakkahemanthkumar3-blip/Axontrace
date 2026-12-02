import sqlite3
from datetime import datetime

DB_PATH = "deepshield.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute('''
        CREATE TABLE IF NOT EXISTS scan_history (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            filename    TEXT NOT NULL,
            file_type   TEXT NOT NULL,
            result      TEXT NOT NULL,
            confidence  REAL NOT NULL,
            scanned_at  TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

def save_scan(filename, file_type, result, confidence):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        'INSERT INTO scan_history (filename, file_type, result, confidence, scanned_at) VALUES (?,?,?,?,?)',
        (filename, file_type, result, confidence,
         datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    )
    conn.commit()
    conn.close()

def get_all_scans():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        'SELECT id, filename, file_type, result, confidence, scanned_at FROM scan_history ORDER BY id DESC'
    ).fetchall()
    conn.close()
    return rows

# ── Helpers used by the REST API (api.py) ──────────────────────────
def _row_to_dict(row):
    return {
        'id':         row[0],
        'filename':   row[1],
        'file_type':  row[2],
        'result':     row[3],
        'confidence': row[4],
        'scanned_at': row[5],
    }

def save_scan_returning_id(filename, file_type, result, confidence):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.execute(
        'INSERT INTO scan_history (filename, file_type, result, confidence, scanned_at) VALUES (?,?,?,?,?)',
        (filename, file_type, result, confidence,
         datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    )
    conn.commit()
    scan_id = cur.lastrowid
    conn.close()
    return scan_id

def query_scans(limit=20, offset=0, file_type=None, result=None):
    where, params = [], []
    if file_type:
        where.append('file_type = ?')
        params.append(file_type)
    if result:
        where.append('UPPER(result) = ?')
        params.append(result.upper())
    clause = ('WHERE ' + ' AND '.join(where)) if where else ''
    conn = sqlite3.connect(DB_PATH)
    total = conn.execute(f'SELECT COUNT(*) FROM scan_history {clause}', params).fetchone()[0]
    rows = conn.execute(
        f'SELECT id, filename, file_type, result, confidence, scanned_at '
        f'FROM scan_history {clause} ORDER BY id DESC LIMIT ? OFFSET ?',
        params + [limit, offset]
    ).fetchall()
    conn.close()
    return [_row_to_dict(r) for r in rows], total

def get_scan(scan_id):
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute(
        'SELECT id, filename, file_type, result, confidence, scanned_at FROM scan_history WHERE id = ?',
        (scan_id,)
    ).fetchone()
    conn.close()
    return _row_to_dict(row) if row else None

def delete_scan(scan_id):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.execute('DELETE FROM scan_history WHERE id = ?', (scan_id,))
    conn.commit()
    deleted = cur.rowcount > 0
    conn.close()
    return deleted

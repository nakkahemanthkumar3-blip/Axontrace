# AxonTrace REST API (v1)

Base URL: `http://localhost:5000/api/v1` (port `7860` in Docker / Hugging Face Spaces).
All responses are JSON. Uploads are `multipart/form-data` with the file in the `file` field (max 100 MB).

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Service status |
| POST | `/scans/image` | Scan an image (`jpg, jpeg, png, webp`) |
| POST | `/scans/video` | Scan a video (`mp4, avi, mov`) |
| POST | `/scans/audio` | Scan audio (`mp3, wav, ogg, m4a, webm`) |
| POST | `/scans/url` | Scan media hosted elsewhere. JSON `{"url": "https://...", "type": "image\|video\|audio"}` (`type` optional) |
| GET | `/scans` | List scans. Query: `limit` (1-100, default 20), `offset`, `type` (image/video/audio), `result` (REAL/FAKE) |
| GET | `/scans/<id>` | Get one scan |
| DELETE | `/scans/<id>` | Delete a scan (204) |

## Examples

```bash
curl -F "file=@face.jpg" http://localhost:5000/api/v1/scans/image
curl "http://localhost:5000/api/v1/scans?type=image&result=FAKE&limit=5"
curl -X DELETE http://localhost:5000/api/v1/scans/3
```

Successful scan (`201 Created`, with a `Location` header):

```json
{
  "id": 3, "filename": "face.jpg", "file_type": "image",
  "result": "FAKE", "percent": "93.0%", "confidence": 0.93,
  "details": { "model_score": "...", "biometric_score": "...", "face_used": "..." }
}
```

## Errors

```json
{ "error": { "code": "invalid_file_type", "message": "Allowed image types: jpeg, jpg, png, webp" } }
```

| Status | Code | Meaning |
|--------|------|---------|
| 400 | `missing_file`, `invalid_params`, `invalid_url`, `blocked_host`, `unresolvable_host` | No file sent / bad parameter / unusable URL |
| 502 / 504 | `fetch_failed`, `too_many_redirects`, `fetch_timeout` | The remote URL could not be downloaded |
| 404 | `not_found` | Unknown scan or URL |
| 413 | `file_too_large` | Over 100 MB (8 MB for live frames/clips) |
| 429 | `busy` | Live endpoints only: server is busy, skip this frame |
| 415 | `invalid_file_type`, `unsupported_media` | Extension / remote content type not allowed |
| 422 | `unprocessable_media` | File was readable but could not be analysed |
| 500 | `scan_failed` | Detector crashed |

## Scan from a URL

```bash
curl -H "Content-Type: application/json" -d '{"url":"https://example.com/clip.mp4"}' http://localhost:5000/api/v1/scans/url
```

The server downloads the file (max 100 MB, 60 s) and scans it like an upload; the result is saved to History.
Only public internet hosts are allowed - localhost, private LAN, link-local and cloud-metadata addresses are
refused (`blocked_host`), redirects are re-checked at every hop. For local testing only, set `ALLOW_PRIVATE_URLS=1`.

## Real-time API (`/api/v1/live`)

For continuous streams: a camera, a microphone, or an external system pushing frames. Each call scans one
frame / audio clip; the server keeps the last 10 results per `session` and returns a stable rolling verdict
(`ANALYZING` until 3 results exist, then `REAL` or `FAKE`). Live scans are **not** written to History.

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/live/frame` | Multipart `file` (jpg/png/webp, max 8 MB) **or** JSON `{"url": "...", "session": "..."}` to pull a snapshot from an external camera/feed |
| POST | `/live/audio` | Multipart `file` (a few seconds of webm/ogg/wav/mp3/m4a) + optional `session` |
| GET | `/live/session/<id>?kind=image\|audio` | Current rolling verdict |
| DELETE | `/live/session/<id>?kind=image\|audio` | Reset a stream |

```bash
# push a frame
curl -F "file=@frame.jpg" -F "session=cam1" http://localhost:5000/api/v1/live/frame
# poll an external snapshot URL
curl -H "Content-Type: application/json" -d '{"url":"https://example.com/camera/latest.jpg","session":"cam1"}' http://localhost:5000/api/v1/live/frame
```

```json
{ "result": "REAL", "percent": "60.2%", "fake_score": 0.3984,
  "stream": { "n": 4, "verdict": "REAL", "percent": "60.2%", "avg_fake_score": 0.3984, "history": [0.39, 0.4, 0.39, 0.4] } }
```

At most 2 scans run at once. When the server is busy it answers `429 busy` - drop that frame and send the next one.
The web version of all this is the **Live** page (`/live`): camera, microphone, and external feed tabs.

### Live frames: what is different from uploads

- Live frames are scored by the trained model plus the biometric checks only. The still-photo heuristics
  (synthetic-scene and face-swap rules) are skipped, because soft, compressed webcam frames trigger them
  even for real faces. No Grad-CAM heatmap is produced.
- A frame with no detectable face returns `{"no_face": true, "stream": ...}` and does not change the verdict.
- Responses include `scores` (`model`, `biometric`, `final`) so you can see what drove a result.

## Link check

`POST /api/v1/scans/link` with `{"url": "https://example.com/login"}`

Judges the web address only (the page is never opened) and is not saved to history. Response:

```json
{"verdict": "DANGEROUS | SUSPICIOUS | NO RED FLAGS | WELL-KNOWN SITE", "host": "...", "reasons": ["..."],
 "model_score": 0.99, "known_bad": false, "known_site": false, "red_flags": 2}
```

Bad input returns `422 invalid_url`. The `/link` page is a form for the same call.

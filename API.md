# AxonTrace REST API (v1)

Base URL: `http://localhost:5000/api/v1` (port `7860` in Docker / Hugging Face Spaces).
All responses are JSON. Uploads are `multipart/form-data` with the file in the `file` field (max 100 MB).

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Service status |
| POST | `/scans/image` | Scan an image (`jpg, jpeg, png, webp`) |
| POST | `/scans/video` | Scan a video (`mp4, avi, mov`) |
| POST | `/scans/audio` | Scan audio (`mp3, wav, ogg, m4a, webm`) |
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
  "details": { "efficientnet_score": "...", "heatmap_url": "..." }
}
```

## Errors

```json
{ "error": { "code": "invalid_file_type", "message": "Allowed image types: jpeg, jpg, png, webp" } }
```

| Status | Code | Meaning |
|--------|------|---------|
| 400 | `missing_file`, `invalid_params` | No file sent / bad query parameter |
| 404 | `not_found` | Unknown scan or URL |
| 413 | `file_too_large` | Over 100 MB |
| 415 | `invalid_file_type` | Extension not allowed for this endpoint |
| 422 | `unprocessable_media` | File was readable but could not be analysed |
| 500 | `scan_failed` | Detector crashed |

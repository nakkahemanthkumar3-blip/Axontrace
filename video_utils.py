import cv2
import os
import subprocess

FRAMES_DIR = os.path.join("static", "frames")


def extract_audio(video_path):
    """Extract the audio track to static/audio/<name>.mp3 using ffmpeg."""
    try:
        audio_dir = os.path.join("static", "audio")
        os.makedirs(audio_dir, exist_ok=True)
        audio_filename = os.path.splitext(os.path.basename(video_path))[0] + ".mp3"
        audio_path = os.path.join(audio_dir, audio_filename)
        result = subprocess.run(
            ["ffmpeg", "-y", "-i", video_path, "-vn", "-acodec", "libmp3lame", "-q:a", "4", audio_path],
            capture_output=True, timeout=180
        )
        if result.returncode != 0 or not os.path.exists(audio_path):
            return None  # no audio track, or ffmpeg failed
        return "/" + audio_path.replace("\\", "/")
    except Exception as e:
        print(f"[Video] Audio extraction failed: {e}")
        return None


def detect_video(video_path):
    from detector import detect_image  # lazy import
    os.makedirs(FRAMES_DIR, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"result": "ERROR", "confidence": 0, "percent": "0%",
                "frames": [], "frames_fake": 0, "frames_total": 0, "audio_path": None}

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS) or 25
    duration     = total_frames / fps

    # Sample 9 frames spread evenly
    num_samples = min(9, max(5, int(duration / 2)))
    # Use offset to avoid starting at frame 0 (often a plain scene)
    offset = total_frames // (num_samples * 2)
    sample_positions = [offset + int(i * (total_frames - offset * 2) / num_samples)
                        for i in range(num_samples)]

    frame_paths = []
    for pos in sample_positions:
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ret, frame = cap.read()
        if ret:
            fname = f"frame_{pos}.jpg"
            fpath = os.path.join(FRAMES_DIR, fname)
            cv2.imwrite(fpath, frame)
            frame_paths.append((pos, fpath))
    cap.release()

    if not frame_paths:
        return {"result": "ERROR", "confidence": 0, "percent": "0%",
                "frames": [], "frames_fake": 0, "frames_total": 0, "audio_path": None}

    # ── Per-frame detection (face frames only; the model judges faces) ──
    frame_results = []
    fake_count    = 0
    judged        = 0

    for idx, (pos, fpath) in enumerate(frame_paths):
        try:
            detection = detect_image(fpath, live=True)
        except Exception as e:
            print(f"[Video] Frame {idx+1} error: {e}")
            continue
        thumb = f"/static/frames/frame_{pos}.jpg"
        if not detection.get("face_found"):
            frame_results.append({"frame_num": idx + 1, "result": "NO FACE", "confidence": "-", "thumb_url": thumb})
            continue
        judged += 1
        if detection["result"] == "FAKE":
            fake_count += 1
        frame_results.append({
            "frame_num":  idx + 1,
            "result":     detection["result"],
            "confidence": detection["percent"],
            "thumb_url":  thumb,
        })

    if judged == 0:
        return {"result": "ERROR", "reason": "No face was found in the sampled frames of this video",
                "confidence": 0, "percent": "0%", "frames": frame_results,
                "frames_fake": 0, "frames_total": len(frame_results), "audio_path": None}

    # The verdict is the share of face frames flagged: a few false alarms on a real video stay below it.
    fake_ratio = fake_count / judged
    result     = "FAKE" if fake_ratio >= 0.5 else "REAL"
    confidence = fake_ratio if result == "FAKE" else 1.0 - fake_ratio
    print(f"[Video] {fake_count}/{judged} face frames flagged -> {result} ({confidence*100:.1f}%)")

    audio_path = extract_audio(video_path)

    return {
        "result":       result,
        "confidence":   round(confidence, 4),
        "percent":      f"{confidence * 100:.1f}%",
        "frames":       frame_results,
        "frames_fake":  fake_count,
        "frames_total": len(frame_results),
        "audio_path":   audio_path
    }
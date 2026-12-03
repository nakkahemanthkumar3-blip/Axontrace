import cv2
import os
import subprocess
import numpy as np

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


def analyze_ai_animation(frame_path):
    try:
        img = cv2.imread(frame_path)
        if img is None:
            return 0.0

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        avg_sat  = float(np.mean(hsv[:, :, 1]))
        f        = np.fft.fft2(gray)
        fshift   = np.fft.fftshift(f)
        freq_std = float(np.std(np.log1p(np.abs(fshift))))
        noise    = gray.astype(float) - cv2.GaussianBlur(gray, (5, 5), 0).astype(float)
        noise_std = float(np.std(noise))
        b, g, r  = cv2.split(img)
        bg_corr  = abs(float(np.corrcoef(b.flatten(), g.flatten())[0, 1]))
        gr_corr  = abs(float(np.corrcoef(g.flatten(), r.flatten())[0, 1]))
        avg_corr = (bg_corr + gr_corr) / 2.0

        score = 0.0
        if avg_sat > 100:    score += 0.30
        elif avg_sat > 85:   score += 0.15
        if freq_std > 1.40:  score += 0.25
        elif freq_std > 1.35: score += 0.12
        if noise_std < 3.5:  score += 0.20
        elif noise_std < 5.0: score += 0.10
        if avg_corr > 0.88:  score += 0.25
        elif avg_corr > 0.82: score += 0.12

        print(f"[AnimDetect] sat={avg_sat:.1f} freq={freq_std:.3f} noise={noise_std:.2f} corr={avg_corr:.3f} → {score:.3f}")
        return min(score, 1.0)

    except Exception as e:
        print(f"[AnimDetect] Error: {e}")
        return 0.0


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

    # ── Animation detection on ALL sampled frames ──────────────
    anim_scores = [analyze_ai_animation(fpath) for _, fpath in frame_paths]
    avg_anim    = float(np.mean(anim_scores))
    max_anim    = float(np.max(anim_scores))
    print(f"[Video] Anim scores: avg={avg_anim:.3f} max={max_anim:.3f}")

    # ── Per-frame detection ─────────────────────────────────────
    frame_results = []
    fake_count    = 0

    for idx, (pos, fpath) in enumerate(frame_paths):
        try:
            detection    = detect_image(fpath)
            anim_score   = anim_scores[idx]

            # Use max of model + animation for frame result
            model_fake = detection["confidence"] if detection["result"] == "FAKE" \
                         else 1.0 - detection["confidence"]

            # If animation strong — blend it in heavily
            if anim_score >= 0.50:
                frame_score  = (anim_score * 0.65) + (model_fake * 0.35)
            else:
                frame_score  = (model_fake * 0.70) + (anim_score * 0.30)

            frame_result = "FAKE" if frame_score >= 0.45 else "REAL"
            frame_conf   = frame_score if frame_result == "FAKE" else 1.0 - frame_score

            frame_results.append({
                "frame_num":  idx + 1,
                "result":     frame_result,
                "confidence": f"{frame_conf * 100:.1f}%",
                "thumb_url":  f"/static/frames/frame_{pos}.jpg"
            })
            if frame_result == "FAKE":
                fake_count += 1

        except Exception as e:
            print(f"[Video] Frame {idx+1} error: {e}")

    if not frame_results:
        return {"result": "ERROR", "confidence": 0, "percent": "0%",
                "frames": [], "frames_fake": 0, "frames_total": 0, "audio_path": None}

    fake_ratio = fake_count / len(frame_results)

    # ── Final verdict — use max_anim as strong signal ───────────
    # If ANY frame has very high animation score → strong FAKE signal
    if max_anim >= 0.75:
        final_score = (max_anim * 0.55) + (avg_anim * 0.20) + (fake_ratio * 0.25)
        print(f"[Video] High anim detected: max={max_anim:.3f} avg={avg_anim:.3f} fake_ratio={fake_ratio:.3f} → {final_score:.3f}")
    elif avg_anim >= 0.45:
        final_score = (avg_anim * 0.50) + (fake_ratio * 0.50)
        print(f"[Video] Moderate anim: avg={avg_anim:.3f} → {final_score:.3f}")
    else:
        final_score = fake_ratio
        print(f"[Video] Model only: fake_ratio={fake_ratio:.3f}")

    result     = "FAKE" if final_score >= 0.40 else "REAL"
    confidence = final_score if result == "FAKE" else 1.0 - final_score
    print(f"[Video] RESULT: {result}  CONFIDENCE: {confidence*100:.1f}%")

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
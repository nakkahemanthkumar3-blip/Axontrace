import os
import cv2
import numpy as np
from biometric import run_biometric_checks
from ensemble import ensemble_detect
from gradcam import generate_gradcam

FAKE_THRESHOLD = 0.46


# ── FACE-SWAP DEEPFAKE DETECTOR ─────────────────────────────────────
def detect_faceswap(image_path):
    """
    Detects face-swap deepfakes (Rashmika type) by analyzing:
    1. Noise inconsistency between face and body regions
    2. Sharpness mismatch (swapped face is often sharper/smoother)
    3. Edge artifacts at face boundary (blending seam)
    4. Color/skin tone mismatch between face and surrounding area
    5. GAN frequency artifacts in face region
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            return 0.0, "Could not analyze"

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        # Detect face
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(50, 50))

        if len(faces) == 0:
            return 0.0, "No face detected for swap analysis"

        # Use largest face
        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])

        # Face region
        face_roi  = img[y:y+fh, x:x+fw]
        face_gray = gray[y:y+fh, x:x+fw]

        if face_roi.size == 0:
            return 0.0, "Face region too small"

        # ── Feature 1: Noise inconsistency ──────────────────────
        def get_noise(region_gray):
            r = region_gray.astype(float)
            blur = cv2.GaussianBlur(r.astype(np.float32), (5, 5), 0)
            return float(np.std(r - blur))

        face_noise = get_noise(face_gray)

        # Body region (below face)
        body_y = min(y + fh + 10, h - 1)
        body_region = gray[body_y:min(body_y + fh, h), x:x+fw]
        body_noise = get_noise(body_region) if body_region.size > 100 else face_noise

        noise_diff = abs(face_noise - body_noise)

        # ── Feature 2: Sharpness mismatch ───────────────────────
        face_lap = float(cv2.Laplacian(face_gray, cv2.CV_64F).var())

        # Background sharpness (exclude face area)
        bg_gray = gray.copy()
        bg_gray[max(0,y-10):y+fh+10, max(0,x-10):x+fw+10] = 0
        bg_vals  = bg_gray[bg_gray > 5]
        bg_lap   = float(np.var(bg_vals)) if len(bg_vals) > 100 else face_lap
        sharp_ratio = face_lap / (bg_lap + 1e-6)

        # ── Feature 3: Boundary edge artifacts ──────────────────
        # Real faces blend naturally; swapped faces have sharp seams
        face_mask = np.zeros(gray.shape, np.uint8)
        face_mask[y:y+fh, x:x+fw] = 255
        kernel    = np.ones((7, 7), np.uint8)
        boundary  = cv2.dilate(face_mask, kernel) - cv2.erode(face_mask, kernel)
        edges     = cv2.Canny(gray, 30, 100)
        boundary_count = float(np.sum((boundary > 0) & (edges > 0)))
        boundary_total = float(np.sum(boundary > 0)) + 1
        boundary_density = boundary_count / boundary_total

        # ── Feature 4: Color mismatch (face vs neck/body) ───────
        face_hsv = cv2.cvtColor(face_roi, cv2.COLOR_BGR2HSV)
        face_hue = float(np.mean(face_hsv[:, :, 0]))
        face_sat = float(np.mean(face_hsv[:, :, 1]))

        # Neck region (just below face)
        neck_y1 = min(y + fh, h - 1)
        neck_y2 = min(y + fh + fh//3, h)
        neck_roi = img[neck_y1:neck_y2, max(0, x+fw//4):min(w, x+3*fw//4)]
        if neck_roi.size > 100:
            neck_hsv = cv2.cvtColor(neck_roi, cv2.COLOR_BGR2HSV)
            neck_hue = float(np.mean(neck_hsv[:, :, 0]))
            neck_sat = float(np.mean(neck_hsv[:, :, 1]))
            hue_diff = abs(face_hue - neck_hue)
            sat_diff = abs(face_sat - neck_sat)
        else:
            hue_diff = 0.0
            sat_diff = 0.0

        # ── Feature 5: GAN artifacts in face frequency domain ───
        f        = np.fft.fft2(face_gray)
        fshift   = np.fft.fftshift(f)
        face_freq_std = float(np.std(np.log1p(np.abs(fshift))))

        print(f"[FaceSwap] noise_diff={noise_diff:.3f} sharp_ratio={sharp_ratio:.3f} boundary={boundary_density:.4f} hue_diff={hue_diff:.2f} sat_diff={sat_diff:.2f} freq={face_freq_std:.3f}")

        # ── Scoring ──────────────────────────────────────────────
        score = 0.0

        # Noise mismatch between face and body
        if noise_diff > 3.0:   score += 0.25
        elif noise_diff > 1.5: score += 0.12

        # Face much sharper than background (swapped face is upscaled/sharpened)
        if sharp_ratio > 3.0:   score += 0.20
        elif sharp_ratio > 1.8: score += 0.10

        # Strong boundary artifacts (blending seam)
        if boundary_density > 0.15:   score += 0.20
        elif boundary_density > 0.08: score += 0.10

        # Color mismatch face vs neck
        if hue_diff > 8.0:   score += 0.20
        elif hue_diff > 4.0: score += 0.10
        if sat_diff > 20.0:  score += 0.15
        elif sat_diff > 10.0: score += 0.08

        # GAN frequency artifacts in face
        if face_freq_std > 1.40:  score += 0.15
        elif face_freq_std > 1.35: score += 0.08

        score = min(score, 1.0)

        if score >= 0.50:
            reason = "Face-swap deepfake detected — skin tone mismatch and boundary artifacts found"
        elif score >= 0.35:
            reason = "Possible face-swap — inconsistent face and body characteristics"
        else:
            reason = "No face-swap artifacts detected"

        print(f"[FaceSwap] Score: {score:.3f} — {reason}")
        return score, reason

    except Exception as e:
        print(f"[FaceSwap] Error: {e}")
        return 0.0, "Face-swap analysis failed"


# ── AI ANIMATION / SYNTHETIC SCENE DETECTOR ─────────────────────────
def analyze_local(image_path):
    try:
        img = cv2.imread(image_path)
        if img is None:
            return 0.5, "Could not load image"

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, w = gray.shape

        avg_sat   = float(np.mean(hsv[:, :, 1]))
        f         = np.fft.fft2(gray)
        fshift    = np.fft.fftshift(f)
        mag       = np.log1p(np.abs(fshift))
        freq_std  = float(np.std(mag))
        noise     = gray.astype(float) - cv2.GaussianBlur(gray, (5, 5), 0).astype(float)
        noise_std = float(np.std(noise))
        b, g, r   = cv2.split(img)
        bg_corr   = abs(float(np.corrcoef(b.flatten(), g.flatten())[0, 1]))
        gr_corr   = abs(float(np.corrcoef(g.flatten(), r.flatten())[0, 1]))
        avg_corr  = (bg_corr + gr_corr) / 2.0
        cx, cy    = w // 2, h // 2
        ring      = mag[cy-20:cy+20, cx-20:cx+20]
        ring_unif = float(np.std(ring)) if ring.size > 0 else 0
        edges     = cv2.Canny(gray, 50, 150)
        edge_density = float(np.sum(edges > 0)) / edges.size
        var_std   = float(np.std(np.abs(cv2.Laplacian(gray, cv2.CV_64F))))

        print(f"[Local] sat={avg_sat:.1f} freq={freq_std:.3f} noise={noise_std:.2f} corr={avg_corr:.3f}")

        # AI Animation
        anim_score = 0.0
        if avg_sat > 100:    anim_score += 0.30
        elif avg_sat > 85:   anim_score += 0.15
        if freq_std > 1.40:  anim_score += 0.25
        elif freq_std > 1.35: anim_score += 0.12
        if noise_std < 3.5:  anim_score += 0.20
        elif noise_std < 5.0: anim_score += 0.10
        if avg_corr > 0.88:  anim_score += 0.25
        elif avg_corr > 0.82: anim_score += 0.12

        # AI Realistic scenes
        ai_scene_score = 0.0
        if freq_std > 1.32 and noise_std < 6.0:   ai_scene_score += 0.25
        if avg_corr > 0.80 and avg_sat > 70:       ai_scene_score += 0.20
        if edge_density < 0.03 and noise_std < 6.0: ai_scene_score += 0.15
        if var_std < 20.0:                          ai_scene_score += 0.15

        print(f"[Local] anim={anim_score:.3f} ai_scene={ai_scene_score:.3f}")

        score = max(anim_score, ai_scene_score)

        if anim_score >= 0.50:
            reason = "AI animation or 3D render detected"
        elif ai_scene_score >= 0.45:
            reason = "AI-generated realistic scene detected"
        else:
            reason = "No strong synthetic media signatures detected"

        return min(score, 1.0), reason

    except Exception as e:
        print(f"[Local] Error: {e}")
        return 0.5, "Local analysis failed"


# ── MAIN DETECT FUNCTION ────────────────────────────────────────────
def detect_image(image_path, live=False):
    """Scan one image.

    live=True is for webcam / video-feed frames. The hand-tuned "local" and
    "face-swap" heuristics below were calibrated on sharp still photos: on a soft,
    JPEG-compressed webcam frame they score even a real face as ~0.7 and force a
    FAKE verdict no matter what the model says. So live mode uses only the trained
    model plus the biometric checks, and skips the heatmap.
    """
    print(f"\n[Detector] Scanning: {image_path} (live={live})")

    ensemble  = ensemble_detect(image_path)
    biometric = run_biometric_checks(image_path)
    bio_score  = biometric["biometric_score"]
    face_found = biometric["face_found"]

    if live:
        local_score, local_reason       = 0.0, "Skipped for live frames"
        faceswap_score, faceswap_reason = 0.0, "Skipped for live frames"
    else:
        local_score,    local_reason    = analyze_local(image_path)
        faceswap_score, faceswap_reason = detect_faceswap(image_path)

    # Take strongest signal from local + faceswap
    combined_local = max(local_score, faceswap_score)
    if faceswap_score > local_score:
        local_reason = faceswap_reason

    ensemble_fake_score = ensemble["confidence"] if ensemble["result"] == "FAKE" \
                          else 1.0 - ensemble["confidence"]

    # ── Smart weight fusion ─────────────────────────────────────
    if live:
        final_score = ensemble_fake_score * 0.80 + bio_score * 0.20 if face_found else ensemble_fake_score
    elif face_found:
        if combined_local >= 0.65:
            # Strong local signal (animation or face-swap)
            final_score = (ensemble_fake_score * 0.30) + \
                          (combined_local       * 0.55) + \
                          (bio_score            * 0.15)
            print(f"[Detector] High signal — 30% model + 55% local + 15% bio")
        elif faceswap_score >= 0.35:
            # Moderate face-swap signal
            final_score = (ensemble_fake_score * 0.40) + \
                          (faceswap_score       * 0.45) + \
                          (bio_score            * 0.15)
            print(f"[Detector] Face-swap signal — 40% model + 45% faceswap + 15% bio")
        else:
            final_score = (ensemble_fake_score * 0.60) + \
                          (combined_local       * 0.25) + \
                          (bio_score            * 0.15)
            print(f"[Detector] Normal — 60% model + 25% local + 15% bio")
    else:
        if combined_local >= 0.65:
            final_score = (ensemble_fake_score * 0.35) + (combined_local * 0.65)
        else:
            final_score = (ensemble_fake_score * 0.60) + (combined_local * 0.40)

    print(f"[Detector] ensemble={ensemble_fake_score:.3f} local={local_score:.3f} faceswap={faceswap_score:.3f} final={final_score:.3f}")

    result     = "FAKE" if final_score >= FAKE_THRESHOLD else "REAL"
    confidence = final_score if result == "FAKE" else 1.0 - final_score
    print(f"[Detector] RESULT: {result}  CONFIDENCE: {confidence*100:.1f}%\n")

    # ── Grad-CAM ────────────────────────────────────────────────
    heatmap_url = None
    try:
        if not live:
            heatmap_filename = "heatmap_" + os.path.basename(image_path)
            heatmap_path = os.path.join("static", "heatmaps", heatmap_filename)
            if generate_gradcam(image_path, heatmap_path):
                heatmap_url = f"/static/heatmaps/{heatmap_filename}"
    except Exception as e:
        print(f"[Detector] Heatmap failed: {e}")

    return {
        "result":             result,
        "confidence":         round(confidence, 4),
        "percent":            f"{confidence*100:.1f}%",
        "eye_analysis":       biometric["eye_analysis"],
        "skin_analysis":      biometric["skin_analysis"],
        "face_geometry":      biometric["face_geometry"],
        "frequency":          biometric["frequency"],
        "face_status":        biometric["face_status"],
        "efficientnet_score": ensemble["efficientnet_score"],
        "resnet_score":       ensemble["resnet_score"],
        "svm_score":          ensemble["svm_score"],
        "openai_reason":      local_reason,
        "heatmap_url":        heatmap_url,
        "face_found":         face_found,
        "scores": {
            "model":    round(ensemble_fake_score, 3),
            "local":    round(local_score, 3),
            "faceswap": round(faceswap_score, 3),
            "biometric": round(bio_score, 3),
            "final":    round(final_score, 3),
        },
    }
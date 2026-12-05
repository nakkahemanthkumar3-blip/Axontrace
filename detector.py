import os
import cv2
import numpy as np
from biometric import run_biometric_checks
from facecrop import crop_face_info
from fake_detector import fake_probability

# Upload scans judge one image, so the usual 0.5 cut-off applies.
UPLOAD_THRESHOLD = 0.5
# Live and video frames are compressed and soft, which pushes real faces toward "fake" (measured: 14%
# of real webcam-like frames score above 0.99, but 32% score above 0.9). A per-frame cut-off of 0.99
# keeps ~97% of fakes while the rolling verdict over many frames filters the remaining false alarms.
FRAME_THRESHOLD = 0.99
# A face box covering at least this share of the picture means it is already a close-up.
CLOSEUP_SHARE = 0.30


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

    The model was trained on close-up face photos. So:
    - webcam/video frames (live=True) and photos where the face is small are cropped to the face first,
      judged with the stricter per-frame cut-off; a live frame with no face is not judged at all;
    - a photo that is already a close-up of a face is judged as it is, with the usual 0.5 cut-off.
    """
    crop, share = crop_face_info(image_path)
    face_found = crop is not None
    if live and not face_found:
        return {"result": "REAL", "confidence": 0.0, "percent": "0.0%", "face_found": False,
                "fake_probability": None, "scores": {"model": None}}

    use_crop = face_found and (live or share < CLOSEUP_SHARE)
    threshold = FRAME_THRESHOLD if use_crop else UPLOAD_THRESHOLD
    try:
        prob = fake_probability(crop if use_crop else image_path)
    finally:
        if crop:
            try:
                os.remove(crop)
            except OSError:
                pass

    result = "FAKE" if prob >= threshold else "REAL"
    confidence = prob if result == "FAKE" else 1.0 - prob
    biometric = run_biometric_checks(image_path)       # shown as detail cards, not used for the verdict
    print(f"[Detector] live={live} face={face_found} share={share:.2f} cropped={use_crop} fake_probability={prob:.4f} -> {result}")

    return {
        "result":             result,
        "confidence":         round(confidence, 4),
        "percent":            f"{confidence*100:.1f}%",
        "fake_probability":   round(prob, 4),
        "eye_analysis":       biometric["eye_analysis"],
        "skin_analysis":      biometric["skin_analysis"],
        "face_geometry":      biometric["face_geometry"],
        "frequency":          biometric["frequency"],
        "face_status":        biometric["face_status"],
        "efficientnet_score": f"{prob*100:.1f}%",                     # "ViT detector" card
        "resnet_score":       f"{biometric['biometric_score']*100:.1f}%",   # "Biometric" card
        "svm_score":          "Yes" if face_found else "No (whole image used)",   # "Face found" card
        "heatmap_url":        None,
        "face_found":         face_found,
        "scores": {"model": round(prob, 4), "threshold": threshold, "cropped": use_crop},
    }

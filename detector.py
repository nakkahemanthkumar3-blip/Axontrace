import os

from PIL import Image
from biometric import run_biometric_checks
from facecrop import crop_face_info
from fake_detector import fake_probability
from live_ensemble import judge_frame

# Upload scans judge one image, so the usual 0.5 cut-off applies.
UPLOAD_THRESHOLD = 0.5
# Live and video frames are compressed and soft, which pushes real faces toward "fake" (measured: 14%
# of real webcam-like frames score above 0.99, but 32% score above 0.9). A per-frame cut-off of 0.99
# keeps ~97% of fakes while the rolling verdict over many frames filters the remaining false alarms.
FRAME_THRESHOLD = 0.99
# A face box covering at least this share of the picture means it is already a close-up.
CLOSEUP_SHARE = 0.12


# ── MAIN DETECT FUNCTION ────────────────────────────────────────────
def detect_image(image_path, live=False):
    """Scan one image.

    The model was trained on close-up face photos. So:
    - webcam/video frames (live=True) and photos where the face is small are cropped to the face first,
      judged with the stricter per-frame cut-off; a live frame with no face is not judged at all;
    - a photo that is already a close-up of a face is judged as it is, with the usual 0.5 cut-off.
    """
    try:
        with Image.open(image_path) as probe:
            probe.verify()                      # a corrupt or non-image file must not crash the scan
    except Exception:
        return {"result": "ERROR", "confidence": 0, "percent": "0%", "face_found": False,
                "fake_probability": None, "scores": {"model": None}}

    crop, share = crop_face_info(image_path)
    face_found = crop is not None
    if live and not face_found:
        return {"result": "REAL", "confidence": 0.0, "percent": "0.0%", "face_found": False,
                "fake_probability": None, "scores": {"model": None}}

    use_crop = face_found and (live or share < CLOSEUP_SHARE)
    threshold = FRAME_THRESHOLD if use_crop else UPLOAD_THRESHOLD
    try:
        scored = crop if use_crop else image_path
        prob = fake_probability(scored)
        vit_prob, head = prob, None
        if use_crop:                              # webcam / video frames and small-face photos: ViT + second detector
            judged = judge_frame(scored, prob, FRAME_THRESHOLD)
            if judged:
                prob, head = judged['score'], judged['head']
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
        "model_score":        f"{prob*100:.1f}%",
        "biometric_score":    f"{biometric['biometric_score']*100:.1f}%",
        "face_used":          "Yes" if face_found else "No (whole image used)",
        "heatmap_url":        None,
        "face_found":         face_found,
        "scores": {"model": round(vit_prob, 4), "threshold": threshold, "cropped": use_crop,
                   "head": None if head is None else round(head, 4)},
    }

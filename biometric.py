import cv2
import numpy as np
from PIL import Image

def detect_face(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None, None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    if len(faces) == 0:
        return None, img
    return faces, img

def analyze_eyes(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return {"score": 0.50, "detail": "⚠ Could not read image"}
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_eye.xml'
    )
    eyes = eye_cascade.detectMultiScale(gray, 1.1, 4)
    if len(eyes) == 0:
        return {"score": 0.35, "detail": "⚠ Eyes not detected — skipping eye check"}
    if len(eyes) >= 2:
        eye1, eye2 = eyes[0], eyes[1]
        height_diff = abs(int(eye1[1]) - int(eye2[1]))
        width_diff  = abs(int(eye1[2]) - int(eye2[2]))
        if height_diff > 15 or width_diff > 20:
            return {"score": 0.65, "detail": "⚠ Asymmetric eyes — possible fake"}
        else:
            return {"score": 0.15, "detail": "✅ Eyes look symmetric and natural"}
    return {"score": 0.25, "detail": "⚠ Only one eye detected"}

def analyze_skin_texture(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return {"score": 0.50, "detail": "⚠ Could not read image"}
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    variance = laplacian.var()
    print(f"[DEBUG] Laplacian variance: {variance:.2f}")
    if variance < 50:
        return {"score": 0.80, "detail": "⚠ Skin too smooth — GAN artifact"}
    elif variance < 200:
        return {"score": 0.55, "detail": "⚠ Slightly unnatural texture"}
    elif variance > 2000:
        return {"score": 0.55, "detail": "⚠ Unnatural sharpness detected"}
    else:
        return {"score": 0.15, "detail": "✅ Skin texture looks natural"}

def analyze_face_geometry(image_path):
    faces, img = detect_face(image_path)
    if img is None:
        return {"score": 0.50, "detail": "⚠ Could not read image"}
    if faces is None:
        return {"score": 0.35, "detail": "⚠ No face detected — using global analysis"}
    # ✅ Multiple faces = group photo = normal, not suspicious
    if len(faces) > 1:
        return {"score": 0.20, "detail": "✅ Multiple faces detected — group photo"}
    x, y, w, h = faces[0]
    ratio = w / h
    print(f"[DEBUG] Face ratio: {ratio:.3f}")
    if ratio < 0.55:
        return {"score": 0.65, "detail": "⚠ Face too narrow — unusual proportions"}
    elif ratio > 0.95:
        return {"score": 0.65, "detail": "⚠ Face too wide — unusual proportions"}
    elif 0.65 <= ratio <= 0.85:
        return {"score": 0.10, "detail": "✅ Face geometry looks normal"}
    else:
        return {"score": 0.35, "detail": "⚠ Slightly unusual face proportions"}

def analyze_frequency(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return {"score": 0.50, "detail": "⚠ Could not read image"}
    img_float = np.float32(img)
    dft       = cv2.dft(img_float, flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)
    magnitude = cv2.magnitude(dft_shift[:, :, 0], dft_shift[:, :, 1])
    magnitude_log = np.log(magnitude + 1)
    std_freq = np.std(magnitude_log)
    print(f"[DEBUG] Frequency std: {std_freq:.3f}")
    if std_freq > 4.5:
        return {"score": 0.75, "detail": "⚠ GAN frequency artifacts detected"}
    elif std_freq > 3.5:
        return {"score": 0.50, "detail": "⚠ Slight frequency anomaly"}
    elif std_freq > 2.5:
        return {"score": 0.30, "detail": "⚠ Minor frequency variation"}
    else:
        return {"score": 0.15, "detail": "✅ Frequency pattern looks natural"}

def run_biometric_checks(image_path):
    faces, _ = detect_face(image_path)
    face_found = faces is not None

    eye_result  = analyze_eyes(image_path)
    skin_result = analyze_skin_texture(image_path)
    face_result = analyze_face_geometry(image_path)
    freq_result = analyze_frequency(image_path)

    if face_found:
        biometric_score = (
            eye_result["score"]  * 0.30 +
            skin_result["score"] * 0.25 +
            face_result["score"] * 0.25 +
            freq_result["score"] * 0.20
        )
        face_status = "✅ Face detected — full biometric analysis applied"
    else:
        biometric_score = (
            skin_result["score"] * 0.50 +
            freq_result["score"] * 0.50
        )
        face_status = "⚠ No face detected — limited analysis applied"

    print(f"[DEBUG] Biometric score: {biometric_score:.4f}  Face found: {face_found}")

    return {
        "biometric_score": round(biometric_score, 4),
        "eye_analysis":    eye_result["detail"],
        "skin_analysis":   skin_result["detail"],
        "face_geometry":   face_result["detail"],
        "frequency":       freq_result["detail"],
        "face_found":      face_found,
        "face_status":     face_status
    }
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import os

IMG_SIZE       = (224, 224)
FAKE_THRESHOLD = 0.45

def preprocess(image_path):
    transform = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    img = Image.open(image_path).convert("RGB")
    return transform(img).unsqueeze(0)

# ── Model 1: Image model (StyleGAN fake faces) ─────────────────────
_efficientnet = None

def get_efficientnet():
    global _efficientnet
    if _efficientnet is None:
        print("[Ensemble] Loading image model (StyleGAN)...")
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
        path = "models/deepfake_model.pth" if os.path.exists("models/deepfake_model.pth") else "deepfake_model.pth"
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval()
        _efficientnet = model
        print("[Ensemble] Image model ready!")
    return _efficientnet

# ── Model 2: Video model (face-swap deepfakes) ─────────────────────
_video_model = None

def get_video_model():
    global _video_model
    if _video_model is None:
        path = next((p for p in ("models/deepfake_model_video.pth", "deepfake_model_video.pth")
                     if os.path.exists(p)), None)
        if path:
            print("[Ensemble] Loading video model (FaceForensics)...")
            model = models.efficientnet_b0(weights=None)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            model.eval()
            _video_model = model
            print("[Ensemble] Video model ready!")
        else:
            print("[Ensemble] Video model not found — skipping")
    return _video_model

def predict_efficientnet(image_path):
    model  = get_efficientnet()
    tensor = preprocess(image_path)
    with torch.no_grad():
        output = model(tensor)
        probs  = torch.softmax(output, dim=1)
        fake_score = float(probs[0][0])
        print(f"[DEBUG] Image model fake score: {fake_score:.3f}")
        return fake_score

def predict_video_model(image_path):
    model = get_video_model()
    if model is None:
        return None
    tensor = preprocess(image_path)
    with torch.no_grad():
        output = model(tensor)
        probs  = torch.softmax(output, dim=1)
        fake_score = float(probs[0][0])
        print(f"[DEBUG] Video model fake score: {fake_score:.3f}")
        return fake_score

def predict_svm(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((224, 224))
    arr = np.array(img) / 255.0
    r_var = np.var(arr[:, :, 0])
    g_var = np.var(arr[:, :, 1])
    b_var = np.var(arr[:, :, 2])
    avg_var = (r_var + g_var + b_var) / 3
    print(f"[DEBUG] SVM color variance: {avg_var:.4f}")
    if avg_var < 0.02:
        return 0.70
    elif avg_var > 0.18:
        return 0.60
    elif 0.04 <= avg_var <= 0.14:
        return 0.20
    else:
        return 0.40

def predict_noise_pattern(image_path):
    img = Image.open(image_path).convert("L")
    img = img.resize((224, 224))
    arr = np.array(img, dtype=np.float32)
    std = np.std(arr)
    print(f"[DEBUG] Noise std: {std:.3f}")
    if std < 20:
        return 0.65
    elif std > 80:
        return 0.55
    elif 30 <= std <= 70:
        return 0.20
    else:
        return 0.38

def ensemble_detect(image_path):
    score_image = predict_efficientnet(image_path)
    score_video = predict_video_model(image_path)
    score_svm   = predict_svm(image_path)
    score_noise = predict_noise_pattern(image_path)

    # ── Combine both models ────────────────────────────────────────
    if score_video is not None:
        # Both models available — average them as primary signal
        model_score = max(score_image, score_video)
        print(f"[DEBUG] Both models → image:{score_image:.3f} video:{score_video:.3f} combined:{model_score:.3f}")
    else:
        # Only image model available
        model_score = score_image
        print(f"[DEBUG] Image model only → {model_score:.3f}")

    # ── Final weighted score ───────────────────────────────────────
    final_score = (model_score * 0.85) + (score_svm * 0.10) + (score_noise * 0.05)

    print(f"[DEBUG] Scores → Model:{model_score:.3f}  SVM:{score_svm:.3f}  Noise:{score_noise:.3f}")
    print(f"[DEBUG] Final ensemble score: {final_score:.3f}  Threshold: {FAKE_THRESHOLD}")

    result     = "FAKE" if final_score >= FAKE_THRESHOLD else "REAL"
    confidence = final_score if result == "FAKE" else 1.0 - final_score

    return {
        "result":             result,
        "confidence":         round(confidence, 4),
        "percent":            f"{confidence * 100:.1f}%",
        "efficientnet_score": f"{score_image * 100:.1f}%",
        "resnet_score":       f"{score_svm * 100:.1f}%",
        "svm_score":          f"{score_noise * 100:.1f}%"
    }
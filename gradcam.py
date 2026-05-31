import torch
import torch.nn as nn
import numpy as np
import cv2
from torchvision import models, transforms
from PIL import Image
import os

IMG_SIZE = (224, 224)

def preprocess(image_path):
    transform = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    img = Image.open(image_path).convert("RGB")
    return transform(img).unsqueeze(0)

def generate_gradcam(image_path, output_path):
    try:
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
        model_path = "models/deepfake_model.pth" if os.path.exists("models/deepfake_model.pth") else "deepfake_model.pth"
        model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        model.eval()

        target_layer = model.features[-1]
        gradients = []
        activations = []

        def save_gradient(grad):
            gradients.append(grad)

        def forward_hook(module, input, output):
            activations.append(output)
            output.register_hook(save_gradient)

        handle = target_layer.register_forward_hook(forward_hook)

        tensor = preprocess(image_path)
        output = model(tensor)

        model.zero_grad()
        output[0][0].backward()
        handle.remove()

        if not gradients or not activations:
            return False

        grad = gradients[0].detach().numpy()[0]
        act = activations[0].detach().numpy()[0]
        weights = np.mean(grad, axis=(1, 2))
        cam = np.zeros(act.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * act[i]

        cam = np.maximum(cam, 0)
        if cam.max() > 0:
            cam = cam / cam.max()

        original = cv2.imread(image_path)
        h, w = original.shape[:2]
        cam_resized = cv2.resize(cam, (w, h))
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        overlay = (0.5 * original_rgb + 0.5 * heatmap).astype(np.uint8)

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        Image.fromarray(overlay).save(output_path)
        print(f"[GradCAM] Heatmap saved: {output_path}")
        return True

    except Exception as e:
        print(f"[GradCAM] Error: {e}")
        return False
import cv2
from PIL import Image
import torch
from transformers import ViTForImageClassification, ViTImageProcessor

model = ViTForImageClassification.from_pretrained("prithivMLmods/Deep-Fake-Detector-v2-Model")
processor = ViTImageProcessor.from_pretrained("prithivMLmods/Deep-Fake-Detector-v2-Model")
model.eval()

def detect_cropped(image_path):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = cascade.detectMultiScale(gray, 1.1, 4)
    
    if len(faces) == 0:
        print(f"{image_path} → No face found, using full image")
        face_img = Image.open(image_path).convert('RGB')
    else:
        x,y,w,h = faces[0]
        face_img = Image.fromarray(cv2.cvtColor(img[y:y+h, x:x+w], cv2.COLOR_BGR2RGB))
        print(f"{image_path} → Face cropped {w}x{h}")
    
    inp = processor(images=face_img, return_tensors='pt')
    with torch.no_grad():
        out = model(**inp)
    probs = torch.nn.functional.softmax(out.logits, dim=1).squeeze().tolist()
    label = model.config.id2label[torch.argmax(out.logits, dim=1).item()]
    print(f"Result: {label}  {round(max(probs)*100,1)}%\n")

detect_cropped('test.jpg')
detect_cropped('fake2.jpg')
detect_cropped('real1.jpg')
detect_cropped('real2.jpg')
detect_cropped('fake3.jpg')
detect_cropped('fake4.jpg')
"""Face cropping for live frames.

The image model was trained on tight face crops (FFHQ-style). A webcam frame is a wide shot
with the face covering a small part of it, and resizing the whole frame to 224x224 squashes it
into something the model never saw. Cropping to the face first makes the input match training.
"""
import os
import uuid

import cv2

_cascade = None


def _get_cascade():
    global _cascade
    if _cascade is None:
        _cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    return _cascade


def crop_face(image_path, margin=0.30, min_size=60):
    """Return the path of a square crop around the largest face, or None when no face is found.

    The caller owns the returned temporary file and must delete it.
    """
    return crop_face_info(image_path, margin, min_size)[0]


def crop_face_info(image_path, margin=0.30, min_size=60):
    """Like crop_face, but returns (crop_path, share): the share of the image area the face box covers.

    A high share means the picture is already a close-up of a face (like the training data), so
    cropping again would only zoom in further.
    """
    img = cv2.imread(image_path)
    if img is None:
        return None, 0.0
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = _get_cascade().detectMultiScale(gray, 1.1, 5, minSize=(min_size, min_size))
    if len(faces) == 0:
        return None, 0.0
    x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    side = int(max(fw, fh) * (1 + 2 * margin))
    cx, cy = x + fw // 2, y + fh // 2
    x0, y0 = max(0, cx - side // 2), max(0, cy - side // 2)
    x1, y1 = min(w, x0 + side), min(h, y0 + side)
    crop = img[y0:y1, x0:x1]
    if crop.size == 0:
        return None, 0.0
    out = os.path.join(os.path.dirname(os.path.abspath(image_path)), f'crop_{uuid.uuid4().hex}.jpg')
    cv2.imwrite(out, crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return out, (fw * fh) / float(w * h)

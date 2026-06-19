import cv2
import numpy as np
from PIL import Image
from canvas import pre_transform


def center_on_canvas(bgr: np.ndarray, canvas: int = 64, char_max: int = 20) -> np.ndarray:
    """resize ตัวอักษรให้ด้านยาวสุด = char_max แล้ววางกลาง canvas×canvas"""
    h, w = bgr.shape[:2]
    scale = char_max / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    out = np.full((canvas, canvas, 3), 255, dtype=np.uint8)
    y0 = (canvas - new_h) // 2
    x0 = (canvas - new_w) // 2
    out[y0:y0+new_h, x0:x0+new_w] = resized
    return out


def segment_chars(bgr: np.ndarray, min_area: int = 200) -> list:
    """
    รับรูป BGR → คืน list of tensor [1,1,64,64] เรียงซ้ายไปขวา
    ผ่าน connected components → center_on_canvas → pre_transform
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    num, _, stats, _ = cv2.connectedComponentsWithStats(binary)

    crops = []
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        crops.append((x, bgr[y:y+h, x:x+w]))

    crops.sort(key=lambda c: c[0])

    tensors = [
        pre_transform(Image.fromarray(cv2.cvtColor(center_on_canvas(c), cv2.COLOR_BGR2RGB))).unsqueeze(0)
        for _, c in crops
    ]
    return tensors

import cv2
import numpy as np
from PIL import Image
from canvas import pre_transform


def _merge_close_boxes(boxes: list) -> list:
    """merge box ที่ x-range overlap กัน (จุด i/j จะ overlap กับตัวใต้)"""
    changed = True
    while changed:
        changed = False
        result = []
        used = [False] * len(boxes)
        for i in range(len(boxes)):
            if used[i]:
                continue
            x1, y1, w1, h1 = boxes[i]
            for j in range(i + 1, len(boxes)):
                if used[j]:
                    continue
                x2, y2, w2, h2 = boxes[j]
                if x1 < x2 + w2 and x2 < x1 + w1:
                    nx = min(x1, x2)
                    ny = min(y1, y2)
                    nw = max(x1 + w1, x2 + w2) - nx
                    nh = max(y1 + h1, y2 + h2) - ny
                    boxes[i] = (nx, ny, nw, nh)
                    x1, y1, w1, h1 = boxes[i]
                    used[j] = True
                    changed  = True
            result.append(boxes[i])
        boxes = result
    return boxes


def segment_chars(bgr: np.ndarray, min_area: int = 100) -> list:
    """
    รับรูป BGR (พื้นขาว, อักษรดำ)
    → คืน list of tensor [1,1,28,28] เรียงซ้ายไปขวา
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    num, _, stats, _ = cv2.connectedComponentsWithStats(binary)

    boxes = []
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        boxes.append((x, y, w, h))

    # merge จุด i/j หรือ component ที่ใกล้กันในแนวตั้งให้เป็น box เดียว
    boxes = _merge_close_boxes(boxes)
    boxes.sort(key=lambda b: b[0])

    tensors = []
    for x, y, w, h in boxes:
        crop = bgr[y:y+h, x:x+w]
        side = max(h, w)
        square = np.full((side, side, 3), 255, dtype=np.uint8)
        y0 = (side - h) // 2
        x0 = (side - w) // 2
        square[y0:y0+h, x0:x0+w] = crop
        pil = Image.fromarray(cv2.cvtColor(square, cv2.COLOR_BGR2RGB))
        tensors.append(pre_transform(pil).unsqueeze(0))

    return tensors

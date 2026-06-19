---
name: snn-inference
description: >
  Load และ run inference ด้วย snnTorch CNN-LIF model (.pth) สำหรับ classification task.
  ใช้เมื่อต้องการเรียกใช้ model ที่เทรนแล้ว, แปลง image input ให้ตรง format,
  และ return ผลลัพธ์ prediction กลับมา. ครอบคลุม: โหลด state_dict,
  reset hidden states ระหว่าง inference, รัน num_steps, และ decode spike output.
---

# SNN Inference Skill

## Architecture ที่รองรับ

CNN + snnTorch Leaky (LIF) แบบ `nn.Sequential` ที่มี `init_hidden=True`

```
Input [1,28,28]
  → Conv2d(1,12,5) → MaxPool2d(2) → Leaky
  → Conv2d(12,32,3) → MaxPool2d(2) → Leaky
  → Flatten → Linear(800,10) → Leaky(output=True)
```

---

## Dependencies

```bash
pip install torch torchvision snntorch
```

---

## 1. โครงสร้าง inference module

สร้างไฟล์ `inference.py` แยกออกมา ไม่ต้องรวมกับ GUI:

```python
# inference.py
import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate, utils, spikegen
from torchvision import transforms
from PIL import Image
import numpy as np

# ── Config (ต้องตรงกับตอนเทรนทุกอย่าง) ──
NUM_OUTPUTS = 10
NUM_STEPS   = 50
BETA        = 0.92
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Transform (ลำดับต้องตรงกับ pre_transform ตอนเทรน) ──
pre_transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
])

# ── Build model ──
def build_model():
    spike_grad = surrogate.fast_sigmoid(slope=25)
    net = nn.Sequential(
        nn.Conv2d(1, 12, 5),
        nn.MaxPool2d(2),
        snn.Leaky(beta=BETA, spike_grad=spike_grad, init_hidden=True),

        nn.Conv2d(12, 32, 3),
        nn.MaxPool2d(2),
        snn.Leaky(beta=BETA, spike_grad=spike_grad, init_hidden=True),

        nn.Flatten(),
        nn.Linear(32 * 5 * 5, NUM_OUTPUTS),
        snn.Leaky(beta=BETA, spike_grad=spike_grad, init_hidden=True, output=True),
    ).to(DEVICE)
    return net

# ── Load weights ──
def load_model(pth_path: str):
    net = build_model()
    net.load_state_dict(torch.load(pth_path, map_location=DEVICE))
    net.eval()
    return net

# ── แปลง canvas numpy → tensor (เหมือน load_png ตอนเทรน) ──
def numpy_to_tensor(arr: np.ndarray) -> torch.Tensor:
    """
    arr: HxW numpy uint8, ขาวเป็น background (จาก PyQt canvas)
    → convert RGB → transform → invert (พื้นขาว→ดำ, ตัวเลข→ขาว)
    → shape [1, 1, 28, 28]
    """
    img = Image.fromarray(arr.astype(np.uint8)).convert('RGB')
    tensor = pre_transform(img)        # [1, 28, 28], range [0,1]
    tensor = 1.0 - tensor             # ⚠️ invert: ตรงกับ load_png ตอนเทรน
    return tensor.unsqueeze(0)        # → [1, 1, 28, 28]

# ── Predict รูปเดียว ──
def predict(net, img_tensor: torch.Tensor) -> tuple[int, list[float]]:
    """
    img_tensor: [1, 1, 28, 28]
    returns: (predicted_digit, confidence_per_class)
    """
    img_tensor = img_tensor.to(DEVICE)

    # แปลง pixel intensity → spike train (rate coding)
    # shape: [num_steps, 1, 1, 28, 28]
    spike_data = spikegen.rate(img_tensor, num_steps=NUM_STEPS)

    # ⚠️ reset hidden states ก่อน inference ทุกครั้ง
    utils.reset(net)

    spk_rec = []
    with torch.no_grad():
        for step in range(NUM_STEPS):
            spk, mem = net(spike_data[step])   # input: [1, 1, 28, 28]
            spk_rec.append(spk)                # spk: [1, 10]

    # นับ spike รวมทุก time step → argmax = digit
    spike_counts = torch.stack(spk_rec).sum(dim=0).squeeze(0)  # [10]
    predicted    = spike_counts.argmax().item()
    total        = spike_counts.sum()
    confidence   = (spike_counts / total).tolist() if total > 0 else [0.0] * NUM_OUTPUTS

    return predicted, confidence
```

---

## 2. การ decode ผลลัพธ์ SNN

SNN ไม่ return logits แต่ return **spike counts** — class ที่ชนะคือ class ที่มี spike มากที่สุด:

```
spike_counts = Σ spk_out over all time steps  →  argmax = predicted class
```

confidence score คำนวณจาก softmax ของ spike counts (ไม่ใช่ probability จริง แต่ใช้แสดงผลได้):

```python
confidence_pct = spike_counts[predicted] / spike_counts.sum() * 100
```

---

## 3. ข้อควรระวัง

| ปัญหา | สาเหตุ | วิธีแก้ |
|-------|--------|---------|
| ผลลัพธ์ผิดทุกครั้ง | ลืม reset hidden states | เรียก `utils.reset(net)` ก่อน inference |
| accuracy ต่ำกว่า training | invert สีผิด | canvas ขาว = 0, ตัวเลขดำ = 255 → ต้อง invert ก่อน transform |
| dimension error | tensor shape ไม่ตรง | ตรวจ shape ก่อนส่งเข้า net, ต้องเป็น [1,1,28,28] |
| CUDA error | device ไม่ตรง | ทั้ง model และ tensor ต้องอยู่ใน device เดียวกัน |
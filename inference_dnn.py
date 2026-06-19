import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_OUTPUTS = 46
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# MACs คงที่สำหรับ architecture นี้ (input 64×64)
# Conv1: 32 × 64×64 × (1×5×5)   = 3,276,800
# Conv2: 64 × 32×32 × (32×3×3)  = 18,874,368
# FC1:   16384 × 256             = 4,194,304
# FC2:   256 × 46                =    11,776
TOTAL_MACS = 26_357_248
ENERGY_J   = TOTAL_MACS * 4.6e-12  # ~4.6 pJ/MAC (45nm CMOS estimate)

THAI_MAP = {
     0:'ก',  1:'ข',  2:'ฃ',  3:'ค',  4:'ฅ',  5:'ฆ',  6:'ง',
     7:'จ',  8:'ฉ',  9:'ช', 10:'ซ', 11:'ฌ', 12:'ญ', 13:'ฎ',
    14:'ฏ', 15:'ฐ', 16:'ฑ', 17:'ฒ', 18:'ณ', 19:'ด', 20:'ต',
    21:'ถ', 22:'ท', 23:'ธ', 24:'น', 25:'บ', 26:'ป', 27:'ผ',
    28:'ฝ', 29:'พ', 30:'ฟ', 31:'ภ', 32:'ม', 33:'ย', 34:'ร',
    35:'ฤ', 36:'ล', 37:'ฦ', 38:'ว', 39:'ศ', 40:'ษ', 41:'ส',
    42:'ห', 43:'ฬ', 44:'อ', 45:'ฮ',
}


class ThaiDNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 5, padding=2)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1   = nn.Linear(64 * 16 * 16, 256)
        self.fc2   = nn.Linear(256, NUM_OUTPUTS)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def build_model():
    return ThaiDNN().to(DEVICE)


def load_model(pth_path: str):
    net = build_model()
    net.load_state_dict(torch.load(pth_path, map_location=DEVICE))
    net.eval()
    return net


def predict(net, img_tensor: torch.Tensor) -> tuple[int, str, list[float], float]:
    """returns (predicted_idx, thai_label, confidence_per_class, energy_joules)"""
    img_tensor = img_tensor.to(DEVICE)

    with torch.no_grad():
        logits = net(img_tensor).squeeze(0)  # [46]

    probs      = F.softmax(logits, dim=0)
    predicted  = probs.argmax().item()
    confidence = probs.tolist()

    return predicted, THAI_MAP[predicted], confidence, ENERGY_J

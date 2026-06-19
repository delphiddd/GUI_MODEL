import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate, utils, spikegen

NUM_OUTPUTS = 46
NUM_STEPS   = 25
BETA        = 0.9
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# fan-out ของแต่ละ Leaky layer → layer ถัดไป
# Leaky #0 → Conv2d(32,64,3×3) : 64×3×3 = 576
# Leaky #1 → Linear(16384→256) : 256
# Leaky #2 → Linear(256→46)    : 46
# Leaky #3 (output)             : 0
FAN_OUTS = [576, 256, 46, 0]

THAI_MAP = {
     0:'ก',  1:'ข',  2:'ฃ',  3:'ค',  4:'ฅ',  5:'ฆ',  6:'ง',
     7:'จ',  8:'ฉ',  9:'ช', 10:'ซ', 11:'ฌ', 12:'ญ', 13:'ฎ',
    14:'ฏ', 15:'ฐ', 16:'ฑ', 17:'ฒ', 18:'ณ', 19:'ด', 20:'ต',
    21:'ถ', 22:'ท', 23:'ธ', 24:'น', 25:'บ', 26:'ป', 27:'ผ',
    28:'ฝ', 29:'พ', 30:'ฟ', 31:'ภ', 32:'ม', 33:'ย', 34:'ร',
    35:'ฤ', 36:'ล', 37:'ฦ', 38:'ว', 39:'ศ', 40:'ษ', 41:'ส',
    42:'ห', 43:'ฬ', 44:'อ', 45:'ฮ',
}

def build_model():
    spike_grad = surrogate.fast_sigmoid(slope=25)
    net = nn.Sequential(
        # Block 1: 64x64 → 32x32
        nn.Conv2d(1, 32, 5, padding=2),
        nn.MaxPool2d(2),
        snn.Leaky(beta=BETA, spike_grad=spike_grad, init_hidden=True),

        # Block 2: 32x32 → 16x16
        nn.Conv2d(32, 64, 3, padding=1),
        nn.MaxPool2d(2),
        snn.Leaky(beta=BETA, spike_grad=spike_grad, init_hidden=True),

        # FC: 64*16*16 → 256 → 46
        nn.Flatten(),
        nn.Linear(64 * 16 * 16, 256),
        snn.Leaky(beta=BETA, spike_grad=spike_grad, init_hidden=True),
        nn.Linear(256, NUM_OUTPUTS),
        snn.Leaky(beta=BETA, spike_grad=spike_grad, init_hidden=True, output=True),
    ).to(DEVICE)
    return net


def load_model(pth_path: str):
    net = build_model()
    net.load_state_dict(torch.load(pth_path, map_location=DEVICE))
    net.eval()
    return net


def predict(net, img_tensor: torch.Tensor) -> tuple[int, str, list[float], float]:
    """returns (predicted_idx, thai_label, confidence, energy_joules)"""
    img_tensor = img_tensor.to(DEVICE)
    spike_data = spikegen.rate(img_tensor, num_steps=NUM_STEPS)

    utils.reset(net)

    spk_rec    = []
    total_sops = 0.0

    with torch.no_grad():
        for step in range(NUM_STEPS):
            x = spike_data[step]
            leaky_idx = 0
            for layer in net:
                x = layer(x)
                if isinstance(layer, snn.Leaky):
                    spk = x[0] if isinstance(x, tuple) else x
                    total_sops += spk.detach().float().sum().item() * FAN_OUTS[leaky_idx]
                    leaky_idx += 1
            spk_out = x[0] if isinstance(x, tuple) else x
            spk_rec.append(spk_out)

    spike_counts = torch.stack(spk_rec).sum(dim=0).squeeze(0)  # [46]
    predicted    = spike_counts.argmax().item()
    total        = spike_counts.sum()
    confidence   = (spike_counts / total).tolist() if total > 0 else [0.0] * NUM_OUTPUTS
    energy_j     = total_sops * 0.9e-12  # 0.9 pJ per SOP

    return predicted, THAI_MAP[predicted], confidence, energy_j

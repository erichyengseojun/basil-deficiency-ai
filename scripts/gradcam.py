# gradcam.py
import os, yaml, cv2
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from ultralytics import YOLO
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from torchvision import transforms

CONFIG_PATH = Path(__file__).parent / "config.yaml"
with open(CONFIG_PATH) as f:
    cfg = yaml.safe_load(f)

RUNS_DIR   = Path(cfg["paths"]["runs_dir"]) / cfg["experiment_name"]
MODEL_PATH = RUNS_DIR / "weights" / "best.pt"
DATA_DIR   = Path(cfg["paths"]["data_dir"])
OUT_DIR    = Path(cfg["paths"]["output_dir"]) / "gradcam"
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = cfg["train"]["imgsz"]
DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"


class YOLOWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        if isinstance(out, (tuple, list)):
            return out[0]
        return out


# 모델 로드
yolo = YOLO(str(MODEL_PATH))
torch_model = yolo.model.to(DEVICE).eval()

# ⭐ Grad-CAM 위해 gradient 활성화 (체크포인트 로드 후 꺼져있음)
for p in torch_model.parameters():
    p.requires_grad = True

wrapped = YOLOWrapper(torch_model).to(DEVICE).eval()

# 타겟 레이어: backbone 마지막 블록
try:
    target_layer = torch_model.model[8]
except (IndexError, TypeError):
    convs = [m for m in torch_model.modules() if isinstance(m, torch.nn.Conv2d)]
    target_layer = convs[-2]

target_layers = [target_layer]
print(f"Target layer: {target_layer.__class__.__name__}")

cam = GradCAM(model=wrapped, target_layers=target_layers)

preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

# 클래스별 샘플
N_SAMPLES = 8
total = 0
for cls in ["normal", "p_deficient"]:
    cls_out = OUT_DIR / cls
    cls_out.mkdir(exist_ok=True)
    imgs = sorted((DATA_DIR / "val" / cls).glob("*.*"))[:N_SAMPLES]

    for p in imgs:
        pil_img = Image.open(p).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        rgb = np.array(pil_img).astype(np.float32) / 255.0
        tensor = preprocess(pil_img).unsqueeze(0).to(DEVICE)
        tensor.requires_grad_(True)

        grayscale_cam = cam(input_tensor=tensor)[0]
        visualization = show_cam_on_image(rgb, grayscale_cam, use_rgb=True)

        combined = np.hstack([(rgb * 255).astype(np.uint8), visualization])
        out_path = cls_out / f"gradcam_{p.stem}.png"
        cv2.imwrite(str(out_path),
                    cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
        print(f"  saved: {cls}/{out_path.name}")
        total += 1

print(f"\n✓ Grad-CAM 결과 {total}장: {OUT_DIR}")

# train.py
import os, sys, random, yaml
import numpy as np
import torch
from ultralytics import YOLO
from pathlib import Path

# ── 설정 로드 ──────────────────────────────────────────────
CONFIG_PATH = Path(__file__).parent / "config.yaml"
with open(CONFIG_PATH, "r") as f:
    cfg = yaml.safe_load(f)

# ── 재현성 확보 ─────────────────────────────────────────────
SEED = cfg["seed"]
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True

# ── 환경 정보 출력 ──────────────────────────────────────────
print("=" * 60)
print(f"PyTorch  : {torch.__version__}")
print(f"CUDA     : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU      : {torch.cuda.get_device_name(0)}")
    print(f"VRAM     : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
print(f"Seed     : {SEED}")
print(f"Data dir : {cfg['paths']['data_dir']}")
print("=" * 60)

# ── 데이터셋 검증 ──────────────────────────────────────────
data_dir = Path(cfg["paths"]["data_dir"])
for split in ["train", "val"]:
    for cls in ["normal", "p_deficient"]:
        p = data_dir / split / cls
        n = len(list(p.glob("*.*"))) if p.exists() else 0
        print(f"{split:5s} / {cls:12s}: {n:4d} images")
print("=" * 60)

# ── 모델 로드 ──────────────────────────────────────────────
model = YOLO(cfg["model"]["size"])

# ── 학습 ───────────────────────────────────────────────────
results = model.train(
    data            = str(data_dir),
    epochs          = cfg["train"]["epochs"],
    batch           = cfg["train"]["batch"],
    imgsz           = cfg["train"]["imgsz"],
    patience        = cfg["train"]["patience"],
    workers         = cfg["train"]["workers"],
    device          = cfg["train"]["device"],
    optimizer       = cfg["train"]["optimizer"],
    lr0             = cfg["train"]["lr0"],
    lrf             = cfg["train"]["lrf"],
    weight_decay    = cfg["train"]["weight_decay"],
    cos_lr          = cfg["train"]["cos_lr"],
    label_smoothing = cfg["train"]["label_smoothing"],
    dropout         = cfg["train"]["dropout"],
    save_period     = cfg["train"]["save_period"],
    pretrained      = cfg["model"]["pretrained"],

    # 증강
    flipud       = cfg["augment"]["flipud"],
    fliplr       = cfg["augment"]["fliplr"],
    degrees      = cfg["augment"]["degrees"],
    translate    = cfg["augment"]["translate"],
    scale        = cfg["augment"]["scale"],
    hsv_h        = cfg["augment"]["hsv_h"],
    hsv_s        = cfg["augment"]["hsv_s"],
    hsv_v        = cfg["augment"]["hsv_v"],
    erasing      = cfg["augment"]["erasing"],
    auto_augment = cfg["augment"]["auto_augment"],
    mixup        = cfg["augment"]["mixup"],

    project  = cfg["paths"]["runs_dir"],
    name     = cfg["experiment_name"],
    exist_ok = True,
    seed     = SEED,
    plots    = True,
    verbose  = True,
)

print("\n✓ 학습 완료")
print(f"  결과: {cfg['paths']['runs_dir']}/{cfg['experiment_name']}/")
print(f"  가중치: {cfg['paths']['runs_dir']}/{cfg['experiment_name']}/weights/best.pt")
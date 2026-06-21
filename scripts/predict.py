# predict.py
import argparse, yaml
import numpy as np
from pathlib import Path
from PIL import Image, ImageOps
from ultralytics import YOLO

CONFIG_PATH = Path(__file__).parent / "config.yaml"
with open(CONFIG_PATH) as f:
    cfg = yaml.safe_load(f)

MODEL_PATH = Path(cfg["paths"]["runs_dir"]) / cfg["experiment_name"] / "weights" / "best.pt"

def predict_one(model, img_path, imgsz, tta=False):
    if not tta:
        res = model.predict(str(img_path), imgsz=imgsz,
                            device=0, verbose=False)[0]
        return res.probs.data.cpu().numpy(), res.names

    # TTA: 원본 + 좌우 반전 + 상하 반전 + 90도 회전
    img = Image.open(img_path).convert("RGB")
    variants = [
        img,
        ImageOps.mirror(img),
        ImageOps.flip(img),
        img.rotate(90),
    ]
    probs_list = []
    for v in variants:
        res = model.predict(v, imgsz=imgsz, device=0, verbose=False)[0]
        probs_list.append(res.probs.data.cpu().numpy())
    return np.mean(probs_list, axis=0), res.names

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="이미지 경로 또는 폴더")
    parser.add_argument("--tta", action="store_true", help="TTA 사용")
    args = parser.parse_args()

    model = YOLO(str(MODEL_PATH))
    src = Path(args.source)
    files = [src] if src.is_file() else sorted(src.glob("*.*"))

    print(f"{'파일':40s} {'예측':15s} {'확률':>8s}")
    print("-" * 70)
    for f in files:
        probs, names = predict_one(model, f, cfg["train"]["imgsz"], args.tta)
        idx = int(np.argmax(probs))
        print(f"{f.name:40s} {names[idx]:15s} {probs[idx]*100:7.2f}%")

if __name__ == "__main__":
    main()
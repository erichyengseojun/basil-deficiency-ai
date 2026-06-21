# evaluate.py
import os, yaml
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from PIL import Image
from ultralytics import YOLO
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, auc, precision_recall_curve
)
from tqdm import tqdm
import shutil

# ── 설정 로드 ──────────────────────────────────────────────
CONFIG_PATH = Path(__file__).parent / "config.yaml"
with open(CONFIG_PATH) as f:
    cfg = yaml.safe_load(f)

RUNS_DIR   = Path(cfg["paths"]["runs_dir"]) / cfg["experiment_name"]
MODEL_PATH = RUNS_DIR / "weights" / "best.pt"
DATA_DIR   = Path(cfg["paths"]["data_dir"])
OUT_DIR    = Path(cfg["paths"]["output_dir"]) / "evaluation"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MISCLS_DIR = OUT_DIR / "misclassified"
MISCLS_DIR.mkdir(exist_ok=True)

print(f"모델 로드: {MODEL_PATH}")
model = YOLO(str(MODEL_PATH))

# 클래스 매핑 (알파벳 순: normal=0, p_deficient=1)
class_names = sorted(["normal", "p_deficient"])
name_to_idx = {n: i for i, n in enumerate(class_names)}
print(f"클래스: {class_names}")

# ── Val 폴더 전체 예측 ─────────────────────────────────────
val_dir = DATA_DIR / "val"
y_true, y_pred, y_prob, paths = [], [], [], []

for cls in class_names:
    img_paths = sorted((val_dir / cls).glob("*.*"))
    for p in tqdm(img_paths, desc=f"Predict {cls}"):
        res = model.predict(str(p), imgsz=cfg["train"]["imgsz"],
                            device=0, verbose=False)[0]
        probs = res.probs.data.cpu().numpy()
        # YOLO names는 dict {0: 'normal', 1: 'p_deficient'} 형태
        pred_idx = int(np.argmax(probs))
        pred_name = res.names[pred_idx]

        y_true.append(name_to_idx[cls])
        y_pred.append(name_to_idx[pred_name])
        # p_deficient에 대한 확률 (positive class)
        pos_idx = [i for i, n in res.names.items()
                   if n == "p_deficient"][0]
        y_prob.append(float(probs[pos_idx]))
        paths.append(p)

y_true = np.array(y_true)
y_pred = np.array(y_pred)
y_prob = np.array(y_prob)

# ── 1) Classification Report ────────────────────────────
print("\n=== Classification Report ===")
report = classification_report(
    y_true, y_pred, target_names=class_names, digits=4
)
print(report)
with open(OUT_DIR / "classification_report.txt", "w") as f:
    f.write(report)

# ── 2) Confusion Matrix ─────────────────────────────────
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names,
            cbar=False, annot_kws={"size": 14})
plt.xlabel("Predicted"); plt.ylabel("True")
plt.title(f"Confusion Matrix (Acc = {(y_true == y_pred).mean():.4f})")
plt.tight_layout()
plt.savefig(OUT_DIR / "confusion_matrix.png", dpi=150)
plt.close()

# ── 3) ROC Curve & AUC ──────────────────────────────────
fpr, tpr, _ = roc_curve(y_true, y_prob)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.4f}")
plt.plot([0, 1], [0, 1], "k--", lw=1)
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curve (positive = p_deficient)")
plt.legend(loc="lower right"); plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "roc_curve.png", dpi=150)
plt.close()

# ── 4) Precision-Recall Curve ───────────────────────────
prec, rec, _ = precision_recall_curve(y_true, y_prob)
plt.figure(figsize=(6, 5))
plt.plot(rec, prec, lw=2)
plt.xlabel("Recall"); plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(OUT_DIR / "pr_curve.png", dpi=150)
plt.close()

# ── 5) 오분류 샘플 저장 ───────────────────────────────────
wrong = np.where(y_true != y_pred)[0]
print(f"\n오분류 샘플 수: {len(wrong)} / {len(y_true)}")
for idx in wrong:
    src = paths[idx]
    true_name = class_names[y_true[idx]]
    pred_name = class_names[y_pred[idx]]
    conf = y_prob[idx] if y_pred[idx] == 1 else 1 - y_prob[idx]
    dst = MISCLS_DIR / f"true-{true_name}_pred-{pred_name}_conf-{conf:.2f}_{src.name}"
    shutil.copy(src, dst)

# ── 6) 요약 출력 ───────────────────────────────────────────
print("\n" + "=" * 50)
print(f"Accuracy     : {(y_true == y_pred).mean():.4f}")
print(f"ROC-AUC      : {roc_auc:.4f}")
print(f"결과 저장    : {OUT_DIR}")
print("=" * 50)
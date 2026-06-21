# remove_background.py
from pathlib import Path
from rembg import remove, new_session
from PIL import Image
from tqdm import tqdm

# ── 경로 ─────────────────────────────────────────────
SRC_DIR = Path("/home/dronesim/basil_project/basil_dataset_v2")
DST_DIR = Path("/home/dronesim/basil_project/basil_dataset_v3")

# 배경색 (검정으로 채움 - YOLO가 처리 쉬움)
BG_COLOR = (0, 0, 0)

# u2net 모델 (식물에 잘 맞음)
session = new_session("u2net")

def process_image(src, dst):
    img = Image.open(src).convert("RGB")
    # rembg로 배경 제거 → RGBA 반환
    rgba = remove(img, session=session)
    # 알파 채널로 합성 → 배경을 BG_COLOR로
    bg = Image.new("RGB", rgba.size, BG_COLOR)
    bg.paste(rgba, mask=rgba.split()[3])
    bg.save(dst, quality=95)

# ── 모든 이미지 처리 ──────────────────────────────────
total = 0
for split in ["train", "val"]:
    for cls in ["normal", "p_deficient"]:
        src_dir = SRC_DIR / split / cls
        dst_dir = DST_DIR / split / cls
        dst_dir.mkdir(parents=True, exist_ok=True)
        
        files = sorted(src_dir.glob("*.jpg"))
        for f in tqdm(files, desc=f"{split}/{cls}"):
            process_image(f, dst_dir / f.name)
            total += 1

print(f"\n✓ 배경 제거 완료: {total}장")
print(f"  새 데이터셋: {DST_DIR}")

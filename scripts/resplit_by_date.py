# resplit_by_date.py
import re, shutil
from pathlib import Path
from collections import Counter

# ── 설정 ────────────────────────────────────────────────
SRC_DIR = Path("/home/dronesim/basil_project/basil_dataset")
DST_DIR = Path("/home/dronesim/basil_project/basil_dataset_v2")

TRAIN_DATES = {"20260521", "20260522", "20260523"}
VAL_DATES   = {"20260524", "20260525"}

# ── 모든 파일 수집 ──────────────────────────────────────
all_files = []
for split in ["train", "val"]:
    for cls in ["normal", "p_deficient"]:
        for f in (SRC_DIR / split / cls).glob("*.jpg"):
            all_files.append((f, cls))

print(f"총 파일 수: {len(all_files)}")
print(f"기존 위치: {SRC_DIR}")
print(f"새 위치:   {DST_DIR}\n")

# ── 날짜별 재분배 ──────────────────────────────────────
date_pattern = re.compile(r"^(\d{8})_")
counts = {"train": Counter(), "val": Counter(), "skip": Counter()}
date_dist = {"train": Counter(), "val": Counter()}

for src, cls in all_files:
    m = date_pattern.match(src.name)
    if not m:
        print(f"⚠️  날짜 추출 실패: {src.name}")
        continue
    date = m.group(1)

    if date in TRAIN_DATES:
        target_split = "train"
    elif date in VAL_DATES:
        target_split = "val"
    else:
        counts["skip"][date] += 1
        continue

    dst_dir = DST_DIR / target_split / cls
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, dst_dir / src.name)
    counts[target_split][cls] += 1
    date_dist[target_split][date] += 1

# ── 결과 출력 ──────────────────────────────────────────
print("=== 재분할 결과 ===")
for split in ["train", "val"]:
    total = sum(counts[split].values())
    print(f"\n[{split}] 총 {total}장")
    for cls, n in counts[split].items():
        print(f"  {cls}: {n}장")
    print(f"  날짜 분포: {dict(date_dist[split])}")

if counts["skip"]:
    print(f"\n건너뛴 날짜: {dict(counts['skip'])}")

# ── 누수 검증 ──────────────────────────────────────────
print("\n=== 누수 검증 ===")
train_keys, val_keys = set(), set()
for split, key_set in [("train", train_keys), ("val", val_keys)]:
    for cls in ["normal", "p_deficient"]:
        d = DST_DIR / split / cls
        if d.exists():
            for f in d.glob("*.jpg"):
                # YYYYMMDD_HHMMSS_class 부분만 추출 (upper/lower 무시)
                key = "_".join(f.stem.split("_")[:3])
                key_set.add(key)

overlap = train_keys & val_keys
print(f"train timestamp 종류: {len(train_keys)}")
print(f"val timestamp 종류:   {len(val_keys)}")
print(f"겹치는 timestamp:     {len(overlap)}")
if overlap:
    print("⚠️  누수 있음! 샘플:", list(overlap)[:5])
else:
    print("✅ 누수 없음 - 안전")

print(f"\n새 데이터셋: {DST_DIR}")


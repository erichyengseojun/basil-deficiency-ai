"""
결핍 데이터 오프라인 증강 스크립트

목적: 결핍 클래스 데이터를 증강하여 클래스 불균형 해결
- 원본 train/p_deficient/ 52장
- 증강: 회전 +15°, 회전 -15°, 수평 플립 → 각 원본당 3장 추가
- 결과: 52장 × 4 = 208장 (원본 + 증강)

도메인 특성 반영:
- 검정 배경 채우기 (rembg 처리 데이터셋 일관성 유지)
- 작은 회전 각도 (큰 모서리 인공물 방지)
- 수직 플립 제외 (식물 자연 자세 유지)

실행:
    cd ~/basil_project
    python scripts/augment_deficient.py

⚠️ 주의: 한 번만 실행하세요. 여러 번 실행 시 이미 있는 파일은 자동 스킵됩니다.
"""

import sys
from pathlib import Path
from PIL import Image

# ============= 설정 =============
BASE = Path.home() / "basil_project"
SRC_DIR = BASE / "basil_dataset_v3" / "train" / "p_deficient"

# 적용할 증강 (suffix, transform 함수)
AUGMENTATIONS = [
    ('rot+15', lambda img: img.rotate(15, fillcolor=(0, 0, 0), resample=Image.BILINEAR)),
    ('rot-15', lambda img: img.rotate(-15, fillcolor=(0, 0, 0), resample=Image.BILINEAR)),
    ('flip',   lambda img: img.transpose(Image.FLIP_LEFT_RIGHT)),
]


def main():
    if not SRC_DIR.exists():
        print(f"❌ 폴더 없음: {SRC_DIR}")
        sys.exit(1)

    # 원본 이미지 찾기 (이미 증강된 것 제외)
    suffixes = [s for s, _ in AUGMENTATIONS]
    originals = []
    for ext in ['*.jpg', '*.jpeg', '*.png']:
        for f in SRC_DIR.glob(ext):
            if any(suffix in f.stem for suffix in suffixes):
                continue
            originals.append(f)

    if not originals:
        print(f"❌ 원본 이미지가 없습니다: {SRC_DIR}")
        sys.exit(1)

    print("=" * 50)
    print("결핍 데이터 오프라인 증강")
    print("=" * 50)
    print(f"대상 폴더: {SRC_DIR}")
    print(f"원본 이미지: {len(originals)}장")
    print(f"적용 증강: {suffixes}")
    expected = len(originals) * (1 + len(AUGMENTATIONS))
    print(f"증강 후 예상: {expected}장 (원본 {len(originals)} + 증강 {len(originals)*len(AUGMENTATIONS)})")
    print("=" * 50)

    created, skipped, failed = 0, 0, 0
    for img_path in originals:
        try:
            img = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"  ⚠️ 로드 실패: {img_path.name} ({e})")
            failed += 1
            continue

        for suffix, transform in AUGMENTATIONS:
            new_name = f"{img_path.stem}_{suffix}.jpg"
            new_path = img_path.parent / new_name
            if new_path.exists():
                skipped += 1
                continue
            try:
                aug_img = transform(img)
                aug_img.save(new_path, 'JPEG', quality=95)
                created += 1
            except Exception as e:
                print(f"  ⚠️ 저장 실패: {new_name} ({e})")
                failed += 1

    # 최종 통계
    total = len(list(SRC_DIR.glob('*.jpg')))
    print()
    print(f"✅ 증강 완료")
    print(f"   새로 생성: {created}장")
    print(f"   기존 파일 스킵: {skipped}장")
    if failed > 0:
        print(f"   실패: {failed}장")
    print(f"   최종 결핍 train 데이터: {total}장")
    print()
    print("📋 다음 단계:")
    print("   1. config.yaml 수정 (v5_finetune 설정)")
    print("   2. v2 가중치를 서버로 전송")
    print("   3. python scripts/train.py")


if __name__ == "__main__":
    main()

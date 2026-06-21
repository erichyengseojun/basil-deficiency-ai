"""
바질 결핍 분류 모델 v3 (Enhanced) 학습 스크립트

기존 v2 대비 개선사항:
- 입력 해상도 224 → 384 (작은 결핍 패턴 보존)
- 회전 각도 25° → 45°
- 수직 플립 추가 (다양한 촬영 각도 대응)
- HSV/스케일/시어 증강 강화
- MixUp, Erasing 강화

실행:
    cd ~/basil_project
    python train_v3_enhanced.py

학습 환경:
- Mac M1: device='mps' 또는 'cpu' (시간 약 30~60분)
- RTX 서버: device=0 (시간 약 5~10분)
"""

from pathlib import Path
from ultralytics import YOLO

# ============= 설정 =============
BASE_DIR = Path.home() / "basil_project"
DATA_DIR = BASE_DIR / "basil_dataset_v3"  # 배경 제거된 데이터셋
PROJECT_DIR = BASE_DIR / "runs"
RUN_NAME = "basil_cls_v3_enhanced"

# 학습 환경 선택 (Mac M1: 'mps' 또는 'cpu' / 서버: 0)
# DEVICE = 'cpu'  # Mac M1 안전한 선택. MPS 쓰려면 'mps'로 변경
DEVICE = 0    # RTX 4090 서버

# 입력 해상도 (32의 배수여야 함)
IMG_SIZE = 384  # 기존 224에서 증가

# 배치 크기 (해상도가 커져서 더 작게)
BATCH_SIZE = 32  # 서버 GPU면 16~32까지 가능


def main():
    print("=" * 60)
    print("바질 결핍 분류 모델 v3 (Enhanced) 학습 시작")
    print("=" * 60)
    print(f"  데이터셋: {DATA_DIR}")
    print(f"  입력 해상도: {IMG_SIZE} × {IMG_SIZE} (기존 224 → {IMG_SIZE})")
    print(f"  Device: {DEVICE}")
    print("=" * 60)

    # ImageNet 사전학습 가중치로 시작
    model = YOLO('yolov8s-cls.pt')

    model.train(
        data=str(DATA_DIR),
        epochs=200,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        patience=50,  # Early stopping

        # === 강화된 데이터 증강 ===
        # 색상 증강 (조명 차이 대응 강화)
        hsv_h=0.025,      # 0.015 → 0.025 (색조 변동)
        hsv_s=0.7,        # 0.6 → 0.7 (채도)
        hsv_v=0.5,        # 0.4 → 0.5 (명도)

        # 기하학적 증강 (촬영 각도 다양성)
        degrees=45,       # 25 → 45 (더 큰 회전)
        translate=0.15,   # 평행이동 추가
        scale=0.5,        # 스케일 변화 ±50%
        shear=10,         # 5 → 10 (전단 변형)
        perspective=0.0,  # 원근 변형 (분류엔 보통 0)

        # 플립 (수직/수평 모두)
        flipud=0.5,       # 0 → 0.5 (수직 플립 추가)
        fliplr=0.5,       # 수평 플립 유지

        # 고급 증강
        mixup=0.2,        # 0.15 → 0.2 (두 이미지 혼합)
        erasing=0.4,      # 0.3 → 0.4 (랜덤 마스킹 강화)
        auto_augment='randaugment',

        # === 학습 하이퍼파라미터 ===
        lr0=0.0005,       # 초기 학습률 (기존 유지)
        lrf=0.01,         # 최종 학습률 비율
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=5,
        dropout=0.3,      # 과적합 방지

        # 출력 설정
        project=str(PROJECT_DIR),
        name=RUN_NAME,
        exist_ok=True,
        save=True,
        plots=True,
        verbose=True,
    )

    print("\n" + "=" * 60)
    print("✅ 학습 완료!")
    print(f"📁 결과: {PROJECT_DIR / RUN_NAME}")
    print(f"   - 베스트 가중치: weights/best.pt")
    print(f"   - 학습 곡선: results.png, results.csv")
    print(f"   - Confusion Matrix: confusion_matrix.png")
    print("\n다음 단계:")
    print(f"  1. app.py에서 MODEL_PATH를 v3_enhanced로 변경")
    print(f"  2. IMG_SIZE를 384로 변경")
    print(f"  3. 외부 test 데이터로 평가하여 v2와 성능 비교")
    print("=" * 60)


if __name__ == "__main__":
    main()
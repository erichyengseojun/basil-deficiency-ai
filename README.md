# 🌿 바질 인(P) 결핍 진단 AI 시스템

> **세종대학교 PBL · C조**
> AI 기반 수경재배 바질의 인(P) 결핍 진단 및 처방 시스템

[![Model](https://img.shields.io/badge/Model-YOLOv8s--cls-green)]()
[![Accuracy](https://img.shields.io/badge/Test_Accuracy-97.7%25-brightgreen)]()
[![AUC](https://img.shields.io/badge/ROC--AUC-0.9995-brightgreen)]()
[![F1](https://img.shields.io/badge/F1_Score-0.9773-brightgreen)]()

---

## 📋 프로젝트 개요

본 프로젝트는 수경재배 환경(LG 틔움 미니)에서 자라는 바질의 **인(P) 결핍 여부를 자동 진단**하는 AI 시스템입니다.
단순 분류 모델이 아닌, **YOLOv8 분류 모델 + Claude Vision** 협업 구조로 진단부터 처방까지 자동화했습니다.

### 핵심 차별점

- ✅ **데이터 누수 발견 및 해결**: Grad-CAM 분석을 통한 instance/setup leakage 진단
- ✅ **도메인 친화적 증강 설계**: 7번의 실험을 통한 증강 원칙 확립
- ✅ **배경 무작위화로 메타 누수 차단**: 회색+노이즈 배경으로 모델이 배경을 학습할 수 없게 강제
- ✅ **Multi-AI 진단 파이프라인**: YOLO(분류) + Claude Vision(시각적 묘사 + 처방)

---

## 👥 팀 구성 (C조)

| 이름 | 역할 |
|---|---|
| 박종윤 | 보고서 작성 |
| 이요한 | 발표 자료 제작, 발표, 양액 설계 |
| 전채영 | 발표 자료 제작, LLM활용 |
| 박주아 | 발표 자료 제작, LLM활용 |
| 전형서 | 하드웨어/시스템 구축, AI 모델 개발 |

---

## 🎯 최종 성능 (v7 모델)

| 지표 | 값 |
|---|---|
| Test Accuracy | **97.7%** (88장 중 86장 정확) |
| F1-Score (macro) | **0.9773** |
| ROC-AUC | **0.9995** |
| Val-Test Gap | 2.3%p (과적합 없음) |
| 학습 시간 | 약 10분 (RTX 4090, 26 epochs early stop) |

---

## 📂 폴더 구조

```
basil_submit/
├── README.md                              # 이 파일
├── requirements.txt                       # Python 의존성
│
├── basil_web/                             # ⭐ Flask 웹 데모
│   ├── app.py                             # 웹 서버 (Vision 통합)
│   ├── templates/index.html
│   └── static/
│
├── scripts/                               # 학습/평가/전처리 스크립트
│   ├── config.yaml                        # 학습 설정
│   ├── train.py                           # 학습 스크립트
│   ├── evaluate.py                        # 평가 스크립트
│   ├── prepare_dataset_v4.py              # 데이터 전처리
│   ├── remove_background.py               # rembg 배경 제거
│   ├── replace_background_graybg.py       # 회색+노이즈 배경 적용
│   ├── augment_deficient_v4.py            # 결핍 클래스 오프라인 증강
│   ├── diagnose_v6.py                     # 임계값 분석
│   └── compare_models.py                  # 모델 비교 시각화
│
├── runs_v7/                               # ⭐ 최종 모델 (v7_graybg)
│   ├── weights/
│   │   └── best.pt                        # 모델 가중치 (이거 하나로 추론 가능)
│   ├── results.csv                        # 학습 로그
│   └── results.png                        # 학습 곡선
│
├── runs_v2/                               # v2 백업 모델 (fallback용)
│   └── weights/best.pt
│
├── dataset/                               # 학습 데이터셋 (v4_graybg_augmented)
│   ├── train/{normal, p_deficient}/
│   ├── val/{normal, p_deficient}/
│   └── test/{normal, p_deficient}/        # 외부 평가셋 88장
│
└── outputs/                               # 시각화 및 분석 결과
    ├── visualizations/basil_cls_v7_graybg/  # 학습 곡선, CM, ROC, PR 등
    ├── gradcam/                             # Grad-CAM (v1, v6, v7 비교)
    ├── comparison/model_comparison.png      # v1~v7 비교
    └── diagnosis_v6/                        # 확률 분포 분석
```

---

## ⚙️ 환경 설정

### 시스템 요구사항

- **Python 3.10 이상** (3.10, 3.11, 3.12 권장)
- **운영체제**: macOS / Linux (Windows는 WSL 권장)
- **권장 RAM**: 8GB 이상
- **GPU**: 선택 사항 (CPU로도 추론 가능, 다만 학습은 GPU 권장)

### 설치 방법

```bash
# 1. 압축 해제 후 프로젝트 폴더로 이동
cd basil_submit

# 2. (권장) 가상 환경 생성
python3 -m venv venv
source venv/bin/activate          # macOS/Linux
# venv\Scripts\activate           # Windows

# 3. 의존성 설치
pip install -r requirements.txt
```

### 주요 의존성

- `ultralytics` (YOLOv8)
- `torch`, `torchvision`
- `rembg` (배경 제거)
- `flask` (웹 데모)
- `anthropic` (Claude API)
- `Pillow`, `opencv-python`, `numpy`, `pandas`, `matplotlib`, `scikit-learn`

---

## 🚀 실행 방법

### A. 웹 데모 실행 (가장 쉬운 방법) ⭐ 추천

```bash
cd basil_submit/basil_web

# Claude API 키 설정 (없으면 진단 텍스트가 안 나오지만 분류는 작동)
export ANTHROPIC_API_KEY="your-api-key-here"

# 서버 실행
python app.py
```

→ 브라우저에서 [http://localhost:8000](http://localhost:8000) 접속

**기능:**
- 바질 사진 업로드 → 자동 진단
- 정상 / 인(P) 결핍 확률 표시
- Grad-CAM 시각화
- 식물 영양 어시스턴트의 맞춤 처방

### B. 모델 평가 재현

```bash
cd basil_submit

# config.yaml의 data_dir 경로 확인 후 실행
python scripts/evaluate.py
```

→ Val/Test에 대한 Accuracy, F1, AUC, Confusion Matrix 출력

### C. 모델 재학습 (선택)

```bash
# scripts/config.yaml 수정 후
python scripts/train.py
```

→ 새 가중치가 `runs/{experiment_name}/weights/best.pt`에 저장됨

### D. 전체 파이프라인 (raw 데이터 → 학습)

```bash
# 1. 4분할 + 라벨링
python scripts/prepare_dataset_v4.py

# 2. rembg 배경 제거
python scripts/remove_background.py

# 3. 회색+노이즈 배경 치환 ⭐ 핵심
python scripts/replace_background_graybg.py

# 4. 결핍 데이터 오프라인 증강
python scripts/augment_deficient_v4.py

# 5. 학습
python scripts/train.py
```

---

## 🧠 모델 개발 스토리 (v1 → v7)

| 모델 | 변경점 | Test Acc | 발견 |
|---|---|---|---|
| v1 | 배경 있음, 224 | 50.0% | 데이터 누수 발견 (Grad-CAM이 배경 학습) |
| v2 | rembg 검정 배경 | **97.7%** | 첫 돌파구 |
| v3 | 강한 증강 384 | 84.1% | 증강 역효과 (배경 학습 재발) |
| v4 | 색상 증강만 | 67.0% | 결핍 Recall 36%로 급락 |
| v5 | v2 fine-tune + 결핍 증강 | 100% | 학습 도메인 완벽, 폰 사진 FP 발견 |
| v6 | 정상 데이터 추가 | 50.0% | 배경 메타 누수 재발 |
| **v7** | **회색+노이즈 배경** | **97.7%** | **최종 (배경 학습 차단)** |

### 핵심 발견

1. **외부 검증의 중요성** — Val 100%여도 외부에서는 50%일 수 있음
2. **도메인 친화적 증강 3원칙** — 색상 보존 / 검은 영역 방지 / 식물 자연 자세
3. **배경 무작위화** — 모델이 배경을 학습할 수 없게 강제 차단

---

## ⚠️ 알려진 한계

- **결핍 후기 증상 검출 약함** — 학습 데이터가 자색화 중심
- **Top-down 촬영의 한계** — 측면 증상 검출 불가
- **진정한 OOD 환경** — 폰 사진 등 학습 외 환경에서 도메인 차이 잔존
- **Test 88장의 표본 한계** — Wilson 95% CI: 92.1% ~ 99.4%

---

## 📎 참고 자료

### 외부 링크

- **Raw 이미지 데이터셋 (전체)**: [구글 드라이브 링크 첨부 예정]
- **발표 자료 (HTML)**: 함께 제출됨

### 학습 환경

| 역할 | 하드웨어 | 비고 |
|---|---|---|
| 데이터 수집 | Raspberry Pi 5 (8GB) | 24시간 자동 촬영 |
| 모델 학습 | RTX 4090 24GB, i9-13900K, 125GB RAM | Ubuntu 22.04 |
| 추론 · 웹 서비스 | MacBook M1 (16GB) | macOS, MPS/CPU |

### 활용 기술

- **모델**: YOLOv8s-cls (Ultralytics)
- **배경 제거**: rembg (U2-Net)
- **LLM**: Anthropic Claude (claude-sonnet-4-6)
- **XAI**: Grad-CAM
- **웹**: Flask + 다크 그린 테마 UI

---

## 📝 라이선스 및 데이터 출처

- 본 프로젝트는 세종대학교 학부 PBL 교과목의 연구 결과물입니다.
- 학습용 데이터셋: 직접 수집 (LG 틔움 미니, 라즈베리파이 5)
- 외부 평가셋: PBL 수업 다른 조와의 교환 데이터 (88장)
- 본 시스템은 연구·교육 목적의 데모이며, 실제 농업 진단에 직접 사용해서는 안 됩니다.

---

## ❓ 문의

문제 발생 시 다음을 확인해주세요:

1. **Python 버전** — `python --version` (3.10 이상 필요)
2. **모델 파일 확인** — `runs_v7/weights/best.pt` 존재 여부
3. **API 키** — `ANTHROPIC_API_KEY` 환경변수 (웹 데모 시) --> 개인 키이기 때문에 제거 후 제출하였습니다
4. **포트 충돌** — 8000번 포트 사용 중이면 `app.py`의 `port=8000` 부분 수정

추가 문의: 전형서 010-6204-1072

---

**🌱 The first industry, now first in innovation: agriculture**

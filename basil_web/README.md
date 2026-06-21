# 🌿 Basil Health Diagnosis

AI 기반 바질 인(P) 결핍 진단 웹 시스템

## 기능

- 📷 사진 업로드 (드래그앤드롭 지원)
- 🔍 배경 자동 제거 (rembg / U2-Net)
- 🤖 YOLOv8s-cls 추론 (정상 / 인 결핍)
- 🎯 Grad-CAM 시각화
- 💬 Claude AI 전문가 해설 + 처방 추천

## 설치

### 1. 가상환경 생성 (권장)

```bash
cd ~/basil_project/basil_web
python3 -m venv venv
source venv/bin/activate
```

### 2. 의존성 설치

```bash
pip install -r requirements.txt
```

### 3. Claude API 키 설정

`.env.example` 파일을 `.env`로 복사하고 본인 API 키 입력:

```bash
cp .env.example .env
# .env 파일 열어서 ANTHROPIC_API_KEY 값 채우기
```

API 키 발급: https://console.anthropic.com

### 4. 모델 가중치 확인

다음 경로에 모델이 있어야 합니다:

```
~/basil_project/runs/basil_cls_mac_v2/weights/best.pt
```

## 실행

```bash
python app.py
```

브라우저에서 접속:

- **로컬:** http://localhost:5000
- **같은 와이파이의 다른 기기:** http://[노트북IP]:5000

## 파일 구조

```
basil_web/
├── app.py                  # Flask 백엔드
├── templates/
│   └── index.html          # 프론트엔드
├── static/
│   └── uploads/            # 업로드된 이미지 (자동 생성)
├── requirements.txt        # 의존성
├── .env                    # API 키 (Git에 올리지 않음)
├── .env.example            # 환경변수 예시
└── .gitignore
```

## 처리 흐름

```
사용자 사진 업로드
    ↓
[1] rembg로 배경 자동 제거
    ↓
[2] YOLOv8s-cls로 정상/결핍 분류
    ↓
[3] Grad-CAM으로 모델 판단 근거 시각화
    ↓
[4] Claude API로 진단 해설 + 처방 생성
    ↓
사용자에게 결과 표시
```

## 주의사항

- 첫 실행 시 rembg 모델(약 176MB) 자동 다운로드됨
- Claude API 호출은 비용이 발생합니다 (Sonnet 4.6 기준 매우 저렴, $0.003/요청 수준)
- Mac MPS는 Grad-CAM backprop에 문제가 있어 CPU로 강제 실행됨
- 한 요청당 처리 시간: 약 5~10초 (배경 제거 + 추론 + Grad-CAM + Claude)

## 트러블슈팅

**Q. `ANTHROPIC_API_KEY 환경변수가 설정되지 않았습니다` 경고**

→ `.env` 파일이 `app.py`와 같은 폴더에 있는지 확인. API 키 앞뒤에 따옴표 없이 입력.

**Q. rembg 첫 실행이 너무 느림**

→ U2-Net 모델 다운로드 중. 1회만 발생하고 이후엔 빠릅니다.

**Q. 추론 결과가 이상함**

→ 모델 가중치 경로 확인 (`~/basil_project/runs/basil_cls_mac_v2/weights/best.pt`)

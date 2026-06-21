"""
Basil Health Diagnosis - Flask 백엔드 (v6: Claude Vision으로 증상 위치 묘사)

v5 대비 변경사항:
- Claude가 사진을 직접 보고 증상의 위치와 형태를 구체적으로 묘사
- 모델 진단 결과는 그대로 신뢰 (재평가 X)
- 권장 조치를 관찰된 증상에 맞춰 조정
- 답변 길이는 유지 (max_tokens 800)
"""

import os
import io
import base64
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
import cv2
from PIL import Image, ImageOps
from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO
from rembg import remove
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path.home() / "basil_project"

MODEL_CANDIDATES = [
    BASE_DIR / "runs" / "basil_cls_v7_graybg" / "weights" / "best.pt",
    BASE_DIR / "runs" / "basil_cls_v5_finetune" / "weights" / "best.pt",
    BASE_DIR / "runs" / "basil_cls_mac_v2" / "weights" / "best.pt",
]
MODEL_PATH = next((p for p in MODEL_CANDIDATES if p.exists()), None)
if MODEL_PATH is None:
    raise FileNotFoundError("학습된 모델이 없습니다.")

UPLOAD_DIR = Path(__file__).parent / "static" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ['normal', 'p_deficient']
IMG_SIZE = 384
DEVICE = torch.device('cpu')
USE_TTA = True

ASSISTANT_NAME = "식물 영양 어시스턴트"

GRAY_MIN = 100
GRAY_MAX = 156

# Claude API용 이미지 최대 크기
CLAUDE_IMAGE_MAX_SIZE = 1024

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

print("🌿 모델 로드 중...")
print(f"   가중치: {MODEL_PATH}")
yolo_model = YOLO(str(MODEL_PATH))


class YOLOWrapper(torch.nn.Module):
    def __init__(self, yolo_model):
        super().__init__()
        self.model = yolo_model.model
        for p in self.model.parameters():
            p.requires_grad = True
        for m in self.model.modules():
            if hasattr(m, 'inplace') and m.inplace:
                m.inplace = False

    def forward(self, x):
        out = self.model(x)
        if isinstance(out, tuple):
            out = out[0]
        return out


wrapper = YOLOWrapper(yolo_model).to(DEVICE).eval()

print(f"🤖 {ASSISTANT_NAME} 연결 중...")
if not os.environ.get('ANTHROPIC_API_KEY'):
    print("⚠️  ANTHROPIC_API_KEY 환경변수가 설정되지 않았습니다!")
claude = Anthropic(api_key=os.environ.get('ANTHROPIC_API_KEY', ''))

print(f"✅ 서버 준비 완료 (해상도: {IMG_SIZE}, TTA: 4회, Vision: ON)\n")


def open_image_with_exif(file_or_bytes):
    if isinstance(file_or_bytes, bytes):
        img = Image.open(io.BytesIO(file_or_bytes))
    else:
        img = Image.open(file_or_bytes)
    img = ImageOps.exif_transpose(img)
    return img.convert('RGB')


def remove_background_with_gray_noise(img_bytes):
    """rembg + 회색+노이즈 배경 치환"""
    bg_removed = remove(img_bytes)
    bg_img = Image.open(io.BytesIO(bg_removed))

    if bg_img.mode == 'RGBA':
        alpha = np.array(bg_img.split()[3])
        rgb = np.array(bg_img.convert('RGB'))

        mask = alpha < 10
        if mask.sum() > 0:
            h, w = rgb.shape[:2]
            noise = np.random.randint(GRAY_MIN, GRAY_MAX,
                                       size=(h, w, 3), dtype=np.uint8)
            rgb[mask] = noise[mask]

        return Image.fromarray(rgb)
    return bg_img


def img_to_base64(img, format='JPEG'):
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    buf = io.BytesIO()
    if img.mode == 'RGBA' and format == 'JPEG':
        bg = Image.new('RGB', img.size, (128, 128, 128))
        bg.paste(img, mask=img.split()[3])
        img = bg
    img.save(buf, format=format, quality=85)
    return f"data:image/{format.lower()};base64," + base64.b64encode(buf.getvalue()).decode('utf-8')


def encode_image_for_claude(img, max_size=CLAUDE_IMAGE_MAX_SIZE):
    """Claude API용 이미지 인코딩 (리사이즈 + base64)"""
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)

    w, h = img.size
    if max(w, h) > max_size:
        ratio = max_size / max(w, h)
        new_w = int(w * ratio)
        new_h = int(h * ratio)
        img = img.resize((new_w, new_h), Image.LANCZOS)

    buf = io.BytesIO()
    if img.mode == 'RGBA':
        bg = Image.new('RGB', img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        img = bg
    img.save(buf, format='JPEG', quality=85)
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def predict_single(image_path):
    pred = yolo_model.predict(str(image_path), verbose=False, imgsz=IMG_SIZE)[0]
    probs = pred.probs.data.cpu().numpy()
    names = pred.names
    normal_idx = [k for k, v in names.items() if v == 'normal'][0]
    pdef_idx = [k for k, v in names.items() if v == 'p_deficient'][0]
    return float(probs[normal_idx]), float(probs[pdef_idx])


def predict_with_tta(image_path):
    """도메인 친화적 TTA — 4회 (원본 + 회전 ±15° + 좌우 플립)"""
    img = Image.open(image_path)
    p_normals, p_defs = [], []
    transforms = [
        ("original", lambda x: x),
        ("rot+15",   lambda x: x.rotate(15, expand=False, fillcolor=(128,128,128))),
        ("rot-15",   lambda x: x.rotate(-15, expand=False, fillcolor=(128,128,128))),
        ("flip_lr",  lambda x: x.transpose(Image.FLIP_LEFT_RIGHT)),
    ]
    for name, transform in transforms:
        transformed = transform(img)
        tmp_path = image_path.parent / f"_tta_{name}.jpg"
        transformed.save(tmp_path, 'JPEG', quality=90)
        p_n, p_d = predict_single(tmp_path)
        p_normals.append(p_n)
        p_defs.append(p_d)
        tmp_path.unlink()

    avg_normal = float(np.mean(p_normals))
    avg_def = float(np.mean(p_defs))
    return {
        'p_normal': avg_normal,
        'p_deficient': avg_def,
        'pred_class': 'normal' if avg_normal > avg_def else 'p_deficient',
        'tta_std': float(np.std(p_defs)),
    }


def predict(image_path):
    if USE_TTA:
        return predict_with_tta(image_path)
    p_n, p_d = predict_single(image_path)
    return {
        'p_normal': p_n,
        'p_deficient': p_d,
        'pred_class': 'normal' if p_n > p_d else 'p_deficient',
        'tta_std': 0.0,
    }


def compute_gradcam(image_path, target_class):
    img = Image.open(image_path).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
    img_np = np.array(img)
    img_tensor = torch.from_numpy(img_np).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    img_tensor = img_tensor.to(DEVICE)

    target_layer = None
    for module in wrapper.model.modules():
        if isinstance(module, torch.nn.Conv2d):
            target_layer = module

    activations, gradients = {}, {}

    def fwd_hook(m, i, o):
        activations['v'] = o.clone().detach()

    def bwd_hook(m, gi, go):
        gradients['v'] = go[0].clone().detach()

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    try:
        img_tensor = img_tensor.clone().requires_grad_(True)
        output = wrapper(img_tensor)
        score = output[0, target_class]
        wrapper.zero_grad()
        score.backward()
    finally:
        h1.remove()
        h2.remove()

    act = activations['v'][0]
    grad = gradients['v'][0]
    weights = grad.mean(dim=(1, 2))

    cam = torch.zeros(act.shape[1:], dtype=torch.float32)
    for i, w in enumerate(weights):
        cam += w * act[i]
    cam = F.relu(cam)
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()

    cam_np = cam.cpu().numpy()
    cam_resized = cv2.resize(cam_np, (img_np.shape[1], img_np.shape[0]))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = (0.5 * heatmap + 0.5 * img_np).astype(np.uint8)
    return overlay


def get_confidence_level(p_def, tta_std=0.0):
    if tta_std > 0.15:
        return "low", "낮음 (예측 변동 큼)"
    if p_def > 0.85 or p_def < 0.15:
        return "high", "높음"
    elif p_def > 0.65 or p_def < 0.35:
        return "medium", "보통"
    else:
        return "low", "낮음 (경계 케이스)"


def get_diagnosis(pred_result, original_img):
    """AI 어시스턴트 진단 - 모델 결과 신뢰 + 사진의 시각적 디테일 보강"""
    p_def = pred_result['p_deficient']
    p_norm = pred_result['p_normal']
    pred_class = pred_result['pred_class']
    confidence_key, confidence_label = get_confidence_level(p_def, pred_result.get('tta_std', 0))

    is_deficient = pred_class == 'p_deficient'

    # 원본 이미지를 Claude용으로 인코딩
    image_base64 = encode_image_for_claude(original_img)

    system_prompt = """당신은 수경재배 식물 영양학 전문가입니다. AI 분류 모델의 진단 결과를 받고 사진을 직접 관찰하여, 증상의 구체적 위치와 형태를 묘사하고 그에 맞는 처방을 제공합니다.

원칙:
1. 모델의 진단 결과는 신뢰합니다 (재평가하거나 반박하지 않음)
2. 사진을 직접 보고 증상이 어디에 어떻게 나타나는지 구체적으로 묘사합니다
   - 잎의 위치 (상단/하단, 좌측/우측, 가장자리/중심부)
   - 증상의 형태 (반점, 변색, 말림, 갈변 등)
   - 진행 정도 (초기/중기/후기)
3. 관찰된 증상의 위치와 정도에 맞춰 권장 조치를 조정합니다
4. 간결하게 작성합니다. 불필요한 설명을 피하고 구체적 정보만 전달합니다
5. 한국어로 마크다운 형식을 사용합니다
6. 사진에서 명확히 보이지 않는 부분은 추측하지 않고 "사진상 명확히 보이지 않음" 등으로 표현합니다"""

    if is_deficient:
        user_prompt = f"""AI 모델 진단: **인(P) 결핍** (결핍 확률 {p_def*100:.1f}%, 신뢰도 {confidence_label})

첨부된 사진을 직접 관찰하고 다음 3개 섹션으로 답변해주세요:

## 관찰된 증상
사진에서 보이는 결핍 증상의 위치, 형태, 진행 정도를 구체적으로 묘사 (3-4문장)
예: "좌측 잎의 가장자리부터 안쪽으로 자색화 진행", "잎 끝 부분 약간의 갈변", "전반적으로 잎이 어두운 녹색"

## 생리학적 설명
관찰된 증상이 인(P) 결핍과 어떻게 연관되는지 (2-3문장)

## 권장 조치
관찰된 증상 위치와 정도에 맞춘 구체적 조치 (3-4개 항목)"""
    else:
        user_prompt = f"""AI 모델 진단: **정상** (정상 확률 {p_norm*100:.1f}%, 신뢰도 {confidence_label})

첨부된 사진을 직접 관찰하고 다음 3개 섹션으로 답변해주세요:

## 관찰된 상태
사진에서 보이는 건강한 특징을 구체적으로 묘사 (잎의 색상, 형태, 광택 등, 2-3문장)

## 유지 관리
현재의 건강 상태 유지를 위한 방법 (3-4개 항목)

## 예방적 점검
주기적으로 확인할 사항 (2-3개 항목)"""

    response = claude.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=800,
        system=system_prompt,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": image_base64,
                        },
                    },
                    {
                        "type": "text",
                        "text": user_prompt,
                    }
                ],
            }
        ]
    )
    return response.content[0].text


@app.route('/')
def index():
    return render_template('index.html', assistant_name=ASSISTANT_NAME)


@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        if 'image' not in request.files:
            return jsonify({'error': '이미지 파일이 없습니다.'}), 400

        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': '파일이 선택되지 않았습니다.'}), 400

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')

        print(f"[{timestamp}] EXIF 보정...")
        original_bytes = file.read()
        original_img = open_image_with_exif(original_bytes)
        original_path = UPLOAD_DIR / f"{timestamp}_original.jpg"
        original_img.save(original_path, 'JPEG', quality=90)

        buf = io.BytesIO()
        original_img.save(buf, 'PNG')
        corrected_bytes = buf.getvalue()

        print(f"[{timestamp}] 배경 처리 (회색+노이즈)...")
        bg_processed_img = remove_background_with_gray_noise(corrected_bytes)
        bg_processed_path = UPLOAD_DIR / f"{timestamp}_bgprocessed.jpg"
        bg_processed_img.save(bg_processed_path, 'JPEG', quality=90)

        print(f"[{timestamp}] YOLO 추론 (TTA 4회)...")
        pred_result = predict(bg_processed_path)
        target_class = 0 if pred_result['pred_class'] == 'normal' else 1
        print(f"   → 정상 {pred_result['p_normal']:.3f} / 결핍 {pred_result['p_deficient']:.3f}")

        print(f"[{timestamp}] Grad-CAM 생성...")
        cam_overlay = compute_gradcam(bg_processed_path, target_class)
        cam_img = Image.fromarray(cam_overlay)

        print(f"[{timestamp}] {ASSISTANT_NAME} 응답 생성 (사진 직접 분석)...")
        explanation = get_diagnosis(pred_result, original_img)

        confidence_key, confidence_label = get_confidence_level(
            pred_result['p_deficient'], pred_result['tta_std']
        )

        print(f"[{timestamp}] ✅ 완료 (신뢰도: {confidence_label})")

        return jsonify({
            'original_image': img_to_base64(original_img),
            'bg_removed_image': img_to_base64(bg_processed_img),
            'gradcam_image': img_to_base64(cam_img),
            'prediction': {
                'class': pred_result['pred_class'],
                'class_label': '정상' if pred_result['pred_class'] == 'normal' else '인(P) 결핍',
                'p_normal': pred_result['p_normal'],
                'p_deficient': pred_result['p_deficient'],
                'tta_std': pred_result['tta_std'],
                'confidence_key': confidence_key,
                'confidence_label': confidence_label,
            },
            'explanation': explanation,
        })

    except Exception as e:
        print(f"❌ 에러: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'분석 중 오류가 발생했습니다: {str(e)}'}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000, debug=False, threaded=True)
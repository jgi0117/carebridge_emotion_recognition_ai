# emotion_recognition/src/inference/gradio_emotion_app.py

from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torchvision import models, transforms
import mediapipe as mp


# =========================================================
# 0. 경로 설정
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "output"
    / "emotion_classifier_v3"
    / "mobilenetv3_v3_over60_20260430_184721_best.pth"
)

IMAGE_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CROP_MARGIN = 0.25


# =========================================================
# 1. 한글 폰트
# =========================================================

def get_korean_font(size=20):
    for font_path in [
        r"C:\Windows\Fonts\malgun.ttf",
        r"C:\Windows\Fonts\malgunbd.ttf",
    ]:
        if Path(font_path).exists():
            return ImageFont.truetype(font_path, size=size)
    return ImageFont.load_default()


# =========================================================
# 2. 모델 로드
# =========================================================

def load_model(model_path):
    checkpoint = torch.load(model_path, map_location=DEVICE)

    class_to_idx = checkpoint["class_to_idx"]
    idx_to_class = {int(k): v for k, v in checkpoint["idx_to_class"].items()}

    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, len(class_to_idx))

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    print(f"[MODEL LOADED] {model_path}")
    print(f"[DEVICE] {DEVICE}")
    print(f"[CLASSES] {idx_to_class}")

    return model, idx_to_class


MODEL, IDX_TO_CLASS = load_model(MODEL_PATH)


# =========================================================
# 3. 전처리
# =========================================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# =========================================================
# 4. 얼굴 검출
# =========================================================

def detect_face(image_bgr):
    h, w, _ = image_bgr.shape
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    with mp.solutions.face_detection.FaceDetection(
        model_selection=1,
        min_detection_confidence=0.5,
    ) as detector:
        results = detector.process(image_rgb)

    if not results.detections:
        return None

    best_box = None
    best_area = 0

    for det in results.detections:
        bbox = det.location_data.relative_bounding_box

        x = int(bbox.xmin * w)
        y = int(bbox.ymin * h)
        bw = int(bbox.width * w)
        bh = int(bbox.height * h)

        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w, x + bw)
        y2 = min(h, y + bh)

        area = max(0, x2 - x1) * max(0, y2 - y1)

        if area > best_area:
            best_area = area
            best_box = (x1, y1, x2, y2)

    return best_box


def expand_box(box, image_shape, margin=CROP_MARGIN):
    h, w, _ = image_shape
    x1, y1, x2, y2 = box

    bw = x2 - x1
    bh = y2 - y1

    x1 = max(0, int(x1 - bw * margin))
    y1 = max(0, int(y1 - bh * margin))
    x2 = min(w, int(x2 + bw * margin))
    y2 = min(h, int(y2 + bh * margin))

    return x1, y1, x2, y2


def crop_face_with_margin(image_bgr, box):
    x1, y1, x2, y2 = expand_box(box, image_bgr.shape)
    face_bgr = image_bgr[y1:y2, x1:x2]

    if face_bgr.size == 0:
        return None

    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(face_rgb)


# =========================================================
# 5. 결과 이미지 생성
# =========================================================

def make_result_image(image_bgr, result):
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(image_rgb).convert("RGB")
    draw = ImageDraw.Draw(pil_img)

    x1, y1, x2, y2 = result["bbox"]

    draw.rectangle(
        [(x1, y1), (x2, y2)],
        outline=(0, 120, 255),
        width=4,
    )

    font_body = get_korean_font(size=18)

    label = f"{result['top_emotion']} {result['top_probability'] * 100:.1f}%"

    text_x = x1
    text_y = max(0, y1 - 30)

    draw.rectangle(
        [(text_x, text_y), (text_x + 170, text_y + 28)],
        fill=(0, 120, 255),
    )
    draw.text(
        (text_x + 6, text_y + 2),
        label,
        font=font_body,
        fill=(255, 255, 255),
    )

    return pil_img


# =========================================================
# 6. Gradio 추론 함수
# =========================================================

@torch.no_grad()
def predict_gradio(input_image):
    if input_image is None:
        return None, "이미지를 업로드해 주세요.", {}

    image_rgb = np.array(input_image.convert("RGB"))
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    box = detect_face(image_bgr)

    if box is None:
        return input_image, "얼굴을 찾지 못했습니다.", {}

    face = crop_face_with_margin(image_bgr, box)

    if face is None:
        return input_image, "얼굴 crop에 실패했습니다.", {}

    input_tensor = transform(face).unsqueeze(0).to(DEVICE)

    logits = MODEL(input_tensor)
    probs = F.softmax(logits, dim=1)[0].cpu()

    probabilities = []
    label_dict = {}

    for idx, prob in enumerate(probs):
        emotion = IDX_TO_CLASS[idx]
        probability = float(prob)

        probabilities.append({
            "emotion": emotion,
            "probability": probability,
        })
        label_dict[emotion] = probability

    probabilities = sorted(
        probabilities,
        key=lambda x: x["probability"],
        reverse=True,
    )

    result = {
        "bbox": expand_box(box, image_bgr.shape),
        "top_emotion": probabilities[0]["emotion"],
        "top_probability": probabilities[0]["probability"],
        "probabilities": probabilities,
    }

    result_image = make_result_image(image_bgr, result)

    summary = (
        f"**예측 감정:** {result['top_emotion']}  \n"
        f"**확률:** {result['top_probability'] * 100:.2f}%"
    )

    return result_image, summary, label_dict


# =========================================================
# 7. Gradio UI
# =========================================================

with gr.Blocks(title="60대 이상 얼굴 감정 분류 Demo") as demo:
    gr.Markdown("### 60대 이상 얼굴 감정 분류 Demo")

    with gr.Row(equal_height=True):
        with gr.Column(scale=1):
            input_image = gr.Image(
                label="이미지 업로드",
                type="pil",
                height=300,
            )

            run_btn = gr.Button(
                "감정 분석 실행",
                variant="primary",
                size="sm",
            )

        with gr.Column(scale=1):
            output_image = gr.Image(
                label="결과 이미지",
                type="pil",
                height=300,
            )

        with gr.Column(scale=1):
            output_label = gr.Label(
                label="감정 확률 분포",
                num_top_classes=5,
            )

            output_text = gr.Markdown(label="추론 결과")

    run_btn.click(
        fn=predict_gradio,
        inputs=input_image,
        outputs=[output_image, output_text, output_label],
    )

    input_image.change(
        fn=predict_gradio,
        inputs=input_image,
        outputs=[output_image, output_text, output_label],
    )


if __name__ == "__main__":
    demo.launch()
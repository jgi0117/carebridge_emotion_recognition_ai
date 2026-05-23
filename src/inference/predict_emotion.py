from pathlib import Path
import argparse

import cv2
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

MODEL_PATH = PROJECT_ROOT / "output" / "emotion_classifier_v3" / "mobilenetv3_v3_over60_20260430_184721_best.pth"
PREVIEW_PATH = PROJECT_ROOT / "output" / "emotion_classifier" / "bbox_preview_v2.jpg"

IMAGE_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CROP_MARGIN = 0.25
CANVAS_MIN_WIDTH = 520


# =========================================================
# 1. 한글 폰트
# =========================================================

def get_korean_font(size=24):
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

    return model, idx_to_class


# =========================================================
# 3. 얼굴 검출
# =========================================================

def detect_face(image_bgr):
    h, w, _ = image_bgr.shape
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    with mp.solutions.face_detection.FaceDetection(
        model_selection=1,
        min_detection_confidence=0.5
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


# =========================================================
# 4. bbox 확장
# =========================================================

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


# =========================================================
# 5. 얼굴 crop
# =========================================================

def crop_face_with_margin(image_bgr, box, margin=CROP_MARGIN):
    x1, y1, x2, y2 = expand_box(box, image_bgr.shape, margin=margin)
    face_bgr = image_bgr[y1:y2, x1:x2]

    if face_bgr.size == 0:
        return None

    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(face_rgb)


# =========================================================
# 6. 전처리
# =========================================================

def get_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


# =========================================================
# 7. 결과 이미지 저장
# =========================================================

def save_result_visualization(image_bgr, box, result):
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(image_rgb).convert("RGB")
    draw = ImageDraw.Draw(pil_img)

    x1, y1, x2, y2 = expand_box(box, image_bgr.shape, margin=CROP_MARGIN)

    draw.rectangle(
        [(x1, y1), (x2, y2)],
        outline=(0, 120, 255),
        width=3
    )

    font_title = get_korean_font(size=26)
    font_body = get_korean_font(size=21)

    w, h = pil_img.size
    canvas_w = max(w, CANVAS_MIN_WIDTH)

    # 원본 이미지를 넓은 캔버스 가운데 배치
    image_canvas = Image.new("RGB", (canvas_w, h), color=(255, 255, 255))
    image_x = (canvas_w - w) // 2
    image_canvas.paste(pil_img, (image_x, 0))

    panel_h = 260
    panel = Image.new("RGB", (canvas_w, panel_h), color=(255, 255, 255))
    panel_draw = ImageDraw.Draw(panel)

    title = f"Top Emotion: {result['top_emotion']} ({result['top_probability'] * 100:.2f}%)"
    panel_draw.text((14, 12), title, font=font_title, fill=(0, 0, 0))

    y = 58
    for item in result["probabilities"]:
        text = f"{item['emotion']}: {item['probability'] * 100:.2f}%"
        panel_draw.text((14, y), text, font=font_body, fill=(0, 0, 0))
        y += 29

    output = Image.new("RGB", (canvas_w, h + panel_h), color=(255, 255, 255))
    output.paste(image_canvas, (0, 0))
    output.paste(panel, (0, h))

    PREVIEW_PATH.parent.mkdir(parents=True, exist_ok=True)
    output.save(PREVIEW_PATH)

    print(f"[RESULT IMAGE SAVED] {PREVIEW_PATH}")


# =========================================================
# 8. 추론
# =========================================================

@torch.no_grad()
def predict(image_path):
    model, idx_to_class = load_model(MODEL_PATH)
    transform = get_transform()

    image_bgr = cv2.imread(str(image_path))

    if image_bgr is None:
        raise FileNotFoundError(f"이미지를 읽을 수 없습니다: {image_path}")

    box = detect_face(image_bgr)

    if box is None:
        print("[WARNING] 얼굴을 찾지 못했습니다.")
        return None

    face = crop_face_with_margin(image_bgr, box, margin=CROP_MARGIN)

    if face is None:
        print("[WARNING] 얼굴 crop 실패")
        return None

    input_tensor = transform(face).unsqueeze(0).to(DEVICE)

    logits = model(input_tensor)
    probs = F.softmax(logits, dim=1)[0].cpu()

    results = [
        {
            "emotion": idx_to_class[idx],
            "probability": float(prob)
        }
        for idx, prob in enumerate(probs)
    ]

    results = sorted(results, key=lambda x: x["probability"], reverse=True)

    result = {
        "bbox": expand_box(box, image_bgr.shape, margin=CROP_MARGIN),
        "top_emotion": results[0]["emotion"],
        "top_probability": results[0]["probability"],
        "probabilities": results
    }

    save_result_visualization(image_bgr, box, result)

    return result


# =========================================================
# 9. 실행
# =========================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True)
    args = parser.parse_args()

    result = predict(Path(args.image))

    if result is None:
        return

    print("\n" + "=" * 60)
    print("[추론 결과]")
    print(f"bbox: {result['bbox']}")
    print(f"top emotion: {result['top_emotion']}")
    print(f"top probability: {result['top_probability']:.4f}")

    print("\n[감정 확률 분포]")
    for item in result["probabilities"]:
        print(f"{item['emotion']}: {item['probability'] * 100:.2f}%")


if __name__ == "__main__":
    main()
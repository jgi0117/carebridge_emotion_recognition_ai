from pathlib import Path
import json
import random
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models


# =========================================================
# 0. 설정
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "over60_dataset"
IMAGE_DIR = DATA_DIR / "images"
LABEL_DIR = DATA_DIR / "labels"

OUTPUT_DIR = PROJECT_ROOT / "output" / "emotion_classifier"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_SAVE_PATH = OUTPUT_DIR / "mobilenetv3_small_emotion.pth"

IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 20
LR = 1e-4
VAL_RATIO = 0.2
SEED = 42

EMOTION_CLASSES = ["기쁨", "당황", "분노", "불안", "상처", "슬픔", "중립"]
class_to_idx = {c: i for i, c in enumerate(EMOTION_CLASSES)}
idx_to_class = {i: c for c, i in class_to_idx.items()}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================================================
# 1. Seed 고정
# =========================================================

def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# =========================================================
# 2. bbox 처리
# =========================================================

def get_average_box(item):
    """
    annot_A/B/C의 bbox 평균 사용
    """
    boxes = []

    for key in ["annot_A", "annot_B", "annot_C"]:
        annot = item.get(key)
        if not annot:
            continue

        box = annot.get("boxes")
        if not box:
            continue

        try:
            min_x = float(box["minX"])
            min_y = float(box["minY"])
            max_x = float(box["maxX"])
            max_y = float(box["maxY"])

            if max_x > min_x and max_y > min_y:
                boxes.append([min_x, min_y, max_x, max_y])
        except Exception:
            continue

    if not boxes:
        return None

    avg_box = [
        sum(b[i] for b in boxes) / len(boxes)
        for i in range(4)
    ]

    return avg_box


def crop_face(image, box, margin=0.15):
    """
    bbox 기준 얼굴 crop
    """
    w, h = image.size
    min_x, min_y, max_x, max_y = box

    box_w = max_x - min_x
    box_h = max_y - min_y

    min_x = max(0, int(min_x - box_w * margin))
    min_y = max(0, int(min_y - box_h * margin))
    max_x = min(w, int(max_x + box_w * margin))
    max_y = min(h, int(max_y + box_h * margin))

    if max_x <= min_x or max_y <= min_y:
        return None

    return image.crop((min_x, min_y, max_x, max_y))


# =========================================================
# 3. Dataset
# =========================================================

class EmotionDataset(Dataset):
    def __init__(self, image_dir, label_dir, transform=None):
        self.samples = []
        self.transform = transform

        label_files = sorted(label_dir.glob("*_over60.json"))

        print(f"[LABEL FILES] {len(label_files)}")

        for label_path in label_files:
            emotion = label_path.stem.replace("_over60", "")

            if emotion not in class_to_idx:
                print(f"[SKIP] unknown emotion: {emotion}")
                continue

            emotion_img_dir = image_dir / emotion

            if not emotion_img_dir.exists():
                print(f"[SKIP] image dir 없음: {emotion_img_dir}")
                continue

            with open(label_path, "r", encoding="utf-8") as f:
                annotations = json.load(f)

            for item in annotations:
                filename = item.get("filename")
                if not filename:
                    continue

                img_path = emotion_img_dir / filename

                if not img_path.exists():
                    continue

                box = get_average_box(item)
                if box is None:
                    continue

                self.samples.append({
                    "img_path": img_path,
                    "box": box,
                    "label": class_to_idx[emotion],
                    "emotion": emotion
                })

        print(f"[VALID SAMPLES] {len(self.samples)}")

        class_counts = {}
        for s in self.samples:
            class_counts[s["emotion"]] = class_counts.get(s["emotion"], 0) + 1

        print("[CLASS COUNTS]")
        for k, v in class_counts.items():
            print(f" - {k}: {v}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        image = Image.open(sample["img_path"]).convert("RGB")
        face = crop_face(image, sample["box"])

        if face is None:
            face = image

        if self.transform:
            face = self.transform(face)

        label = torch.tensor(sample["label"], dtype=torch.long)

        return face, label


# =========================================================
# 4. Transform
# =========================================================

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15,
        saturation=0.1
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =========================================================
# 5. Dataset / DataLoader
# =========================================================

full_dataset = EmotionDataset(
    image_dir=IMAGE_DIR,
    label_dir=LABEL_DIR,
    transform=train_transform
)

if len(full_dataset) == 0:
    raise ValueError("학습 가능한 데이터가 없습니다. image와 json 매칭을 먼저 확인하세요.")

val_size = int(len(full_dataset) * VAL_RATIO)
train_size = len(full_dataset) - val_size

train_dataset, val_dataset = random_split(
    full_dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(SEED)
)

# val transform 따로 적용
val_dataset.dataset.transform = val_transform

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# =========================================================
# 6. 모델 정의
# =========================================================

model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)

num_features = model.classifier[-1].in_features
model.classifier[-1] = nn.Linear(num_features, len(EMOTION_CLASSES))

model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)


# =========================================================
# 7. 학습 / 평가 함수
# =========================================================

def train_one_epoch(model, loader):
    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader):
    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)

        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


# =========================================================
# 8. 학습 실행
# =========================================================

best_val_acc = 0.0

print(f"\n[DEVICE] {device}")
print(f"[TRAIN SIZE] {train_size}")
print(f"[VAL SIZE] {val_size}")
print(f"[CLASSES] {class_to_idx}")

for epoch in range(1, EPOCHS + 1):
    train_loss, train_acc = train_one_epoch(model, train_loader)
    val_loss, val_acc = evaluate(model, val_loader)

    print(
        f"[Epoch {epoch:02d}/{EPOCHS}] "
        f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
        f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
    )

    if val_acc > best_val_acc:
        best_val_acc = val_acc

        torch.save({
            "model_state_dict": model.state_dict(),
            "class_to_idx": class_to_idx,
            "idx_to_class": idx_to_class,
            "img_size": IMG_SIZE,
            "model_name": "mobilenet_v3_small",
            "best_val_acc": best_val_acc
        }, MODEL_SAVE_PATH)

        print(f"  ✅ best model saved: {MODEL_SAVE_PATH}")

print("\n학습 완료")
print(f"Best Val Acc: {best_val_acc:.4f}")
print(f"Model saved to: {MODEL_SAVE_PATH}")
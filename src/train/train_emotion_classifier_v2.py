from pathlib import Path
import json
import random
from datetime import datetime

from PIL import Image

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset, WeightedRandomSampler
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

RUN_NAME = datetime.now().strftime("mobilenetv3_v2_%Y%m%d_%H%M%S")

MODEL_SAVE_PATH = OUTPUT_DIR / f"{RUN_NAME}_best.pth"
LOG_EXCEL_PATH = OUTPUT_DIR / "training_log.xlsx"

IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 50
LR = 3e-4
WEIGHT_DECAY = 1e-4
VAL_RATIO = 0.2
SEED = 42
CROP_MARGIN = 0.25

USE_WEIGHTED_SAMPLER = True
USE_CLASS_WEIGHT = True

EMOTION_CLASSES = ["기쁨", "당황", "분노", "불안", "상처", "슬픔", "중립"]
class_to_idx = {c: i for i, c in enumerate(EMOTION_CLASSES)}
idx_to_class = {i: c for c, i in class_to_idx.items()}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================================================
# 1. Seed
# =========================================================

def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# =========================================================
# 2. bbox crop
# =========================================================

def get_average_box(item):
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

    return [
        sum(b[i] for b in boxes) / len(boxes)
        for i in range(4)
    ]


def crop_face(image, box, margin=CROP_MARGIN):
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
# 3. 데이터 인덱스 생성
# =========================================================

def build_samples():
    samples = []

    label_files = sorted(LABEL_DIR.glob("*_over60.json"))
    print(f"[LABEL FILES] {len(label_files)}")

    for label_path in label_files:
        emotion = label_path.stem.replace("_over60", "")

        if emotion not in class_to_idx:
            print(f"[SKIP] unknown emotion: {emotion}")
            continue

        emotion_img_dir = IMAGE_DIR / emotion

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

            samples.append({
                "img_path": str(img_path),
                "box": box,
                "label": class_to_idx[emotion],
                "emotion": emotion,
                "filename": filename
            })

    return samples


# =========================================================
# 4. Dataset
# =========================================================

class EmotionDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        image = Image.open(sample["img_path"]).convert("RGB")
        face = crop_face(image, sample["box"], margin=CROP_MARGIN)

        if face is None:
            face = image

        if self.transform:
            face = self.transform(face)

        label = torch.tensor(sample["label"], dtype=torch.long)

        return face, label


# =========================================================
# 5. 강한 증강
# =========================================================

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    transforms.RandomResizedCrop(
        IMG_SIZE,
        scale=(0.75, 1.0),
        ratio=(0.85, 1.15)
    ),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomApply([
        transforms.RandomRotation(degrees=18)
    ], p=0.6),
    transforms.RandomApply([
        transforms.RandomAffine(
            degrees=0,
            translate=(0.08, 0.08),
            scale=(0.9, 1.1),
            shear=6
        )
    ], p=0.5),
    transforms.RandomPerspective(distortion_scale=0.15, p=0.25),
    transforms.ColorJitter(
        brightness=0.35,
        contrast=0.35,
        saturation=0.25,
        hue=0.04
    ),
    transforms.RandomGrayscale(p=0.15),
    transforms.RandomAutocontrast(p=0.25),
    transforms.RandomAdjustSharpness(sharpness_factor=2.0, p=0.35),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2)),
    transforms.ToTensor(),
    transforms.RandomErasing(
        p=0.25,
        scale=(0.02, 0.12),
        ratio=(0.3, 3.3)
    ),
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
# 6. Excel log
# =========================================================

def append_excel_log(excel_path, sheet_name, new_df):
    excel_path = Path(excel_path)

    if excel_path.exists():
        try:
            existing = pd.read_excel(excel_path, sheet_name=None)
        except Exception:
            existing = {}
    else:
        existing = {}

    if sheet_name in existing:
        existing[sheet_name] = pd.concat(
            [existing[sheet_name], new_df],
            ignore_index=True
        )
    else:
        existing[sheet_name] = new_df

    with pd.ExcelWriter(excel_path, engine="openpyxl", mode="w") as writer:
        for name, df in existing.items():
            df.to_excel(writer, sheet_name=name, index=False)


def save_class_count_log(samples):
    rows = []

    for emotion in EMOTION_CLASSES:
        count = sum(1 for s in samples if s["emotion"] == emotion)
        rows.append({
            "run_name": RUN_NAME,
            "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "emotion": emotion,
            "count": count
        })

    append_excel_log(LOG_EXCEL_PATH, "class_counts", pd.DataFrame(rows))


def save_epoch_log(epoch, train_loss, train_acc, val_loss, val_acc, best_val_acc):
    row = pd.DataFrame([{
        "run_name": RUN_NAME,
        "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "epoch": epoch,
        "train_loss": train_loss,
        "train_acc": train_acc,
        "val_loss": val_loss,
        "val_acc": val_acc,
        "best_val_acc": best_val_acc,
        "model_path": str(MODEL_SAVE_PATH),
        "img_size": IMG_SIZE,
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "epochs": EPOCHS,
        "crop_margin": CROP_MARGIN,
        "augmentation": "strong_v2",
        "model_name": "mobilenet_v3_small"
    }])

    append_excel_log(LOG_EXCEL_PATH, "epoch_logs", row)


def save_run_summary(best_val_acc, train_size, val_size, total_size):
    row = pd.DataFrame([{
        "run_name": RUN_NAME,
        "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": "mobilenet_v3_small",
        "best_val_acc": best_val_acc,
        "total_size": total_size,
        "train_size": train_size,
        "val_size": val_size,
        "img_size": IMG_SIZE,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "crop_margin": CROP_MARGIN,
        "use_weighted_sampler": USE_WEIGHTED_SAMPLER,
        "use_class_weight": USE_CLASS_WEIGHT,
        "model_path": str(MODEL_SAVE_PATH)
    }])

    append_excel_log(LOG_EXCEL_PATH, "run_summary", row)


# =========================================================
# 7. 데이터 준비
# =========================================================

samples = build_samples()

if len(samples) == 0:
    raise ValueError("학습 가능한 데이터가 없습니다. image와 json 매칭을 먼저 확인하세요.")

print(f"[VALID SAMPLES] {len(samples)}")

class_counts = {}
for s in samples:
    class_counts[s["emotion"]] = class_counts.get(s["emotion"], 0) + 1

print("[CLASS COUNTS]")
for k, v in class_counts.items():
    print(f" - {k}: {v}")

save_class_count_log(samples)

indices = list(range(len(samples)))
random.shuffle(indices)

val_size = int(len(samples) * VAL_RATIO)
train_indices = indices[val_size:]
val_indices = indices[:val_size]

train_dataset = EmotionDataset(samples, transform=train_transform)
val_dataset = EmotionDataset(samples, transform=val_transform)

train_subset = Subset(train_dataset, train_indices)
val_subset = Subset(val_dataset, val_indices)

train_labels = [samples[i]["label"] for i in train_indices]

class_sample_counts = torch.zeros(len(EMOTION_CLASSES), dtype=torch.float)

for label in train_labels:
    class_sample_counts[label] += 1

class_weights = 1.0 / torch.clamp(class_sample_counts, min=1.0)
sample_weights = [class_weights[label].item() for label in train_labels]

if USE_WEIGHTED_SAMPLER:
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    shuffle = False
else:
    sampler = None
    shuffle = True

train_loader = DataLoader(
    train_subset,
    batch_size=BATCH_SIZE,
    shuffle=shuffle,
    sampler=sampler,
    num_workers=0
)

val_loader = DataLoader(
    val_subset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# =========================================================
# 8. 모델
# =========================================================

model = models.mobilenet_v3_small(
    weights=models.MobileNet_V3_Small_Weights.DEFAULT
)

num_features = model.classifier[-1].in_features
model.classifier[-1] = nn.Linear(num_features, len(EMOTION_CLASSES))
model = model.to(device)

if USE_CLASS_WEIGHT:
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device),
        label_smoothing=0.05
    )
else:
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=EPOCHS,
    eta_min=LR * 0.05
)


# =========================================================
# 9. 학습 / 평가
# =========================================================

def train_one_epoch(model, loader):
    model.train()

    total_loss = 0.0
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

    total_loss = 0.0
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
# 10. 실행
# =========================================================

best_val_acc = 0.0

print(f"\n[RUN NAME] {RUN_NAME}")
print(f"[DEVICE] {device}")
print(f"[TRAIN SIZE] {len(train_indices)}")
print(f"[VAL SIZE] {len(val_indices)}")
print(f"[CLASSES] {class_to_idx}")
print(f"[LOG EXCEL] {LOG_EXCEL_PATH}")

for epoch in range(1, EPOCHS + 1):
    train_loss, train_acc = train_one_epoch(model, train_loader)
    val_loss, val_acc = evaluate(model, val_loader)

    scheduler.step()

    if val_acc > best_val_acc:
        best_val_acc = val_acc

        torch.save({
            "model_state_dict": model.state_dict(),
            "class_to_idx": class_to_idx,
            "idx_to_class": idx_to_class,
            "img_size": IMG_SIZE,
            "model_name": "mobilenet_v3_small",
            "best_val_acc": best_val_acc,
            "run_name": RUN_NAME,
            "crop_margin": CROP_MARGIN,
            "emotion_classes": EMOTION_CLASSES
        }, MODEL_SAVE_PATH)

        print(f"  ✅ best model saved: {MODEL_SAVE_PATH}")

    save_epoch_log(
        epoch=epoch,
        train_loss=train_loss,
        train_acc=train_acc,
        val_loss=val_loss,
        val_acc=val_acc,
        best_val_acc=best_val_acc
    )

    print(
        f"[Epoch {epoch:03d}/{EPOCHS}] "
        f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
        f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}, "
        f"best_val_acc={best_val_acc:.4f}"
    )

save_run_summary(
    best_val_acc=best_val_acc,
    train_size=len(train_indices),
    val_size=len(val_indices),
    total_size=len(samples)
)

print("\n학습 완료")
print(f"Best Val Acc: {best_val_acc:.4f}")
print(f"Model saved to: {MODEL_SAVE_PATH}")
print(f"Excel log saved to: {LOG_EXCEL_PATH}")
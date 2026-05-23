# emotion_recognition/src/train/train_emotion_classifier_v3.py

from pathlib import Path
import random
from datetime import datetime
from collections import Counter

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

DATA_CSV = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "over60_generation"
    / "over60_face_emotion_dataset.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "output" / "emotion_classifier_v3"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RUN_NAME = datetime.now().strftime("mobilenetv3_v3_over60_%Y%m%d_%H%M%S")

MODEL_SAVE_PATH = OUTPUT_DIR / f"{RUN_NAME}_best.pth"
LOG_EXCEL_PATH = OUTPUT_DIR / "training_log.xlsx"

IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 50
LR = 3e-4
WEIGHT_DECAY = 1e-4
VAL_RATIO = 0.2
SEED = 42

USE_WEIGHTED_SAMPLER = False
USE_CLASS_WEIGHT = True

# 현재 데이터에 실제 존재하는 클래스만 사용
EMOTION_CLASSES = ["기쁨", "당황", "분노", "슬픔", "중립"]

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
# 2. Dataset
# =========================================================

class EmotionCropDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = Image.open(sample["crop_path"]).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = torch.tensor(sample["label"], dtype=torch.long)
        return image, label


# =========================================================
# 3. 데이터 로드
# =========================================================

def build_samples():
    if not DATA_CSV.exists():
        raise FileNotFoundError(f"CSV 파일이 없습니다: {DATA_CSV}")

    df = pd.read_csv(DATA_CSV)

    required_cols = ["crop_path", "emotion_ko"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"필수 컬럼이 없습니다: {col}")

    samples = []

    for _, row in df.iterrows():
        crop_path = Path(str(row["crop_path"]))
        emotion = str(row["emotion_ko"])

        if emotion not in class_to_idx:
            continue

        if not crop_path.exists():
            continue

        samples.append({
            "crop_path": str(crop_path),
            "emotion": emotion,
            "label": class_to_idx[emotion],
        })

    return samples


# =========================================================
# 4. Transform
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
        transforms.RandomRotation(degrees=15)
    ], p=0.5),
    transforms.RandomApply([
        transforms.RandomAffine(
            degrees=0,
            translate=(0.06, 0.06),
            scale=(0.9, 1.1),
            shear=4
        )
    ], p=0.4),
    transforms.ColorJitter(
        brightness=0.3,
        contrast=0.3,
        saturation=0.2,
        hue=0.03
    ),
    transforms.RandomGrayscale(p=0.12),
    transforms.RandomAutocontrast(p=0.25),
    transforms.RandomAdjustSharpness(sharpness_factor=2.0, p=0.3),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
    transforms.ToTensor(),
    transforms.RandomErasing(
        p=0.2,
        scale=(0.02, 0.10),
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
# 5. Excel log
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
    counter = Counter([s["emotion"] for s in samples])

    rows = []
    for emotion in EMOTION_CLASSES:
        rows.append({
            "run_name": RUN_NAME,
            "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "emotion": emotion,
            "count": counter.get(emotion, 0),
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
        "data_csv": str(DATA_CSV),
        "img_size": IMG_SIZE,
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "epochs": EPOCHS,
        "augmentation": "strong_v3_face_crop",
        "model_name": "mobilenet_v3_small",
        "use_weighted_sampler": USE_WEIGHTED_SAMPLER,
        "use_class_weight": USE_CLASS_WEIGHT,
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
        "use_weighted_sampler": USE_WEIGHTED_SAMPLER,
        "use_class_weight": USE_CLASS_WEIGHT,
        "data_csv": str(DATA_CSV),
        "model_path": str(MODEL_SAVE_PATH),
    }])

    append_excel_log(LOG_EXCEL_PATH, "run_summary", row)


# =========================================================
# 6. 데이터 준비
# =========================================================

samples = build_samples()

if len(samples) == 0:
    raise ValueError("학습 가능한 데이터가 없습니다. crop_path와 emotion_ko를 확인하세요.")

print(f"[VALID SAMPLES] {len(samples)}")

class_counts = Counter([s["emotion"] for s in samples])

print("[CLASS COUNTS]")
for emotion in EMOTION_CLASSES:
    print(f" - {emotion}: {class_counts.get(emotion, 0)}")

save_class_count_log(samples)

indices = list(range(len(samples)))
random.shuffle(indices)

val_size = int(len(samples) * VAL_RATIO)
val_indices = indices[:val_size]
train_indices = indices[val_size:]

train_dataset = EmotionCropDataset(samples, transform=train_transform)
val_dataset = EmotionCropDataset(samples, transform=val_transform)

train_subset = Subset(train_dataset, train_indices)
val_subset = Subset(val_dataset, val_indices)

train_labels = [samples[i]["label"] for i in train_indices]

class_sample_counts = torch.zeros(len(EMOTION_CLASSES), dtype=torch.float)

for label in train_labels:
    class_sample_counts[label] += 1

class_weights = 1.0 / torch.clamp(class_sample_counts, min=1.0)
class_weights = class_weights / class_weights.sum() * len(EMOTION_CLASSES)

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
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_subset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)


# =========================================================
# 7. 모델
# =========================================================

model = models.mobilenet_v3_small(
    weights=models.MobileNet_V3_Small_Weights.DEFAULT
)

num_features = model.classifier[-1].in_features
model.classifier[-1] = nn.Linear(num_features, len(EMOTION_CLASSES))
model = model.to(device)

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
# 8. 학습 / 평가 함수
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
# 9. 실행
# =========================================================

best_val_acc = 0.0

print(f"\n[RUN NAME] {RUN_NAME}")
print(f"[DEVICE] {device}")
print(f"[TRAIN SIZE] {len(train_indices)}")
print(f"[VAL SIZE] {len(val_indices)}")
print(f"[CLASSES] {class_to_idx}")
print(f"[CLASS SAMPLE COUNTS] {class_sample_counts.tolist()}")
print(f"[SAMPLER CLASS WEIGHTS] {class_weights.tolist()}")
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
            "emotion_classes": EMOTION_CLASSES,
            "data_csv": str(DATA_CSV),
            "use_weighted_sampler": USE_WEIGHTED_SAMPLER,
            "use_class_weight": USE_CLASS_WEIGHT,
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
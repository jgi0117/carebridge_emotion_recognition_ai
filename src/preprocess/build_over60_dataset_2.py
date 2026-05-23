# emotion_recognition/src/preprocess/build_over60_generation_dataset_2.py

from pathlib import Path
import json
import csv
from collections import Counter
from PIL import Image

# =========================================================
# 1. 경로 설정
# =========================================================

RAW_ROOT = Path(r"emotion_recognition\data\raw")
OUTPUT_DIR = Path(r"emotion_recognition\data\processed\over60_generation")

CSV_PATH = OUTPUT_DIR / "over60_face_emotion_dataset.csv"
CROP_DIR = OUTPUT_DIR / "face_crops"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CROP_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. 설정
# =========================================================

EMOTION_KO_MAP = {
    "happiness": "기쁨",
    "surprise": "당황",
    "anger": "분노",
    "afraid": "불안",
    "sadness": "슬픔",
    "neutral": "중립",
}

EXCLUDE_EMOTIONS = {"disgust", "contempt"}
TARGET_GENERATIONS = {"60's~"}


# =========================================================
# 3. 기본 interpolation JSON만 사용
# =========================================================

json_files = []

for p in RAW_ROOT.rglob("*_interpolation.json"):
    if p.name.startswith("._"):
        continue

    expected_name = f"{p.parent.name}_interpolation.json"

    if p.name == expected_name:
        json_files.append(p)

print(f"[INFO] 사용할 JSON 파일 수: {len(json_files)}")


# =========================================================
# 4. 이미지 인덱스 생성
#    핵심: image_folder + image_id 기준 매칭
# =========================================================

print("[INFO] 이미지 인덱스 생성 중...")

image_index = {}

for img_path in RAW_ROOT.rglob("*.jpg"):
    image_folder = img_path.parent.name
    image_id = img_path.name
    image_index[(image_folder, image_id)] = img_path

print(f"[INFO] 이미지 수: {len(image_index)}")


# =========================================================
# 5. 유틸 함수
# =========================================================

def get_bbox(rect):
    if not isinstance(rect, dict):
        return None

    try:
        x1 = int(rect["min_x"])
        y1 = int(rect["min_y"])
        x2 = int(rect["max_x"])
        y2 = int(rect["max_y"])
        return x1, y1, x2, y2
    except Exception:
        return None


def get_main_emotion(emotion_dict):
    if not isinstance(emotion_dict, dict) or len(emotion_dict) == 0:
        return None, None, None

    main_emotion_en = max(emotion_dict, key=emotion_dict.get)
    main_score = emotion_dict.get(main_emotion_en)

    if main_emotion_en in EXCLUDE_EMOTIONS:
        return None, None, None

    main_emotion_ko = EMOTION_KO_MAP.get(main_emotion_en)

    if main_emotion_ko is None:
        return None, None, None

    return main_emotion_en, main_emotion_ko, main_score


# =========================================================
# 6. 60대 이상 얼굴 데이터 추출
# =========================================================

rows = []

generation_counter = Counter()
emotion_counter_en = Counter()
emotion_counter_ko = Counter()

missing_image_count = 0
missing_bbox_count = 0
excluded_emotion_count = 0
invalid_emotion_count = 0
invalid_crop_count = 0

for json_path in json_files:
    print(f"[PROCESS] {json_path}")

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"[SKIP] JSON read error: {json_path} / {e}")
        continue

    video_id = json_path.parent.name

    for shot in data.get("shot_infos", []):
        image_folder = shot.get("image_folder")

        for visual in shot.get("visual_infos", []):
            image_id = visual.get("image_id")
            frame_id = visual.get("frame_id")
            place = visual.get("place")

            image_path = image_index.get((image_folder, image_id))

            if image_path is None:
                missing_image_count += 1
                continue

            for person_idx, person in enumerate(visual.get("persons", [])):
                person_id = person.get("person_id")
                person_info = person.get("person_info", {})

                generation = person_info.get("generation", "")
                generation_counter[generation] += 1

                if generation not in TARGET_GENERATIONS:
                    continue

                # 핵심: full_rect/bbox 사용 X, face_rect만 사용
                face_rect = person_info.get("face_rect")
                bbox = get_bbox(face_rect)

                if bbox is None:
                    missing_bbox_count += 1
                    continue

                emotion_raw = person_info.get("emotion")

                if not isinstance(emotion_raw, dict):
                    invalid_emotion_count += 1
                    continue

                main_emotion_en = max(emotion_raw, key=emotion_raw.get)

                if main_emotion_en in EXCLUDE_EMOTIONS:
                    excluded_emotion_count += 1
                    continue

                main_emotion_en, main_emotion_ko, main_score = get_main_emotion(emotion_raw)

                if main_emotion_ko is None:
                    invalid_emotion_count += 1
                    continue

                x1, y1, x2, y2 = bbox

                try:
                    img = Image.open(image_path).convert("RGB")
                    w, h = img.size

                    # 이미지 범위 안으로 bbox 보정
                    x1 = max(0, min(x1, w - 1))
                    y1 = max(0, min(y1, h - 1))
                    x2 = max(0, min(x2, w))
                    y2 = max(0, min(y2, h))

                    if x2 <= x1 or y2 <= y1:
                        invalid_crop_count += 1
                        continue

                    crop_name = f"{video_id}_{image_folder}_{frame_id}_{person_idx}_{main_emotion_ko}.jpg"
                    crop_path = CROP_DIR / crop_name

                    crop = img.crop((x1, y1, x2, y2))
                    crop.save(crop_path)

                except Exception as e:
                    print(f"[WARN] crop 실패: {image_path} / {e}")
                    invalid_crop_count += 1
                    continue

                emotion_counter_en[main_emotion_en] += 1
                emotion_counter_ko[main_emotion_ko] += 1

                rows.append({
                    "video_id": video_id,
                    "json_path": str(json_path),
                    "image_path": str(image_path),
                    "crop_path": str(crop_path),
                    "image_folder": image_folder,
                    "image_id": image_id,
                    "frame_id": frame_id,
                    "place": place,
                    "person_idx": person_idx,
                    "person_id": person_id,
                    "generation": generation,
                    "emotion_en": main_emotion_en,
                    "emotion_ko": main_emotion_ko,
                    "emotion_score": main_score,
                    "face_x1": x1,
                    "face_y1": y1,
                    "face_x2": x2,
                    "face_y2": y2,
                    "face_w": x2 - x1,
                    "face_h": y2 - y1,
                })


# =========================================================
# 7. CSV 저장
# =========================================================

fieldnames = [
    "video_id",
    "json_path",
    "image_path",
    "crop_path",
    "image_folder",
    "image_id",
    "frame_id",
    "place",
    "person_idx",
    "person_id",
    "generation",
    "emotion_en",
    "emotion_ko",
    "emotion_score",
    "face_x1",
    "face_y1",
    "face_x2",
    "face_y2",
    "face_w",
    "face_h",
]

with open(CSV_PATH, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)


# =========================================================
# 8. 결과 출력
# =========================================================

print("================================")
print("[DONE] 60대 이상 얼굴 감정 데이터 생성 완료")
print(f"[DONE] 총 데이터 수: {len(rows)}")
print(f"[DONE] CSV 저장: {CSV_PATH}")
print(f"[DONE] 얼굴 crop 저장: {CROP_DIR}")
print("================================")

print("\n[GENERATION 전체 분포]")
for k, v in generation_counter.most_common():
    print(f"{k}: {v}")

print("\n[60대 이상 감정 분포 - 영어]")
for k, v in emotion_counter_en.most_common():
    print(f"{k}: {v}")

print("\n[60대 이상 감정 분포 - 한글]")
for k, v in emotion_counter_ko.most_common():
    print(f"{k}: {v}")

print("\n[누락/제외 정보]")
print(f"missing_image_count    : {missing_image_count}")
print(f"missing_bbox_count     : {missing_bbox_count}")
print(f"excluded_emotion_count : {excluded_emotion_count}")
print(f"invalid_emotion_count  : {invalid_emotion_count}")
print(f"invalid_crop_count     : {invalid_crop_count}")
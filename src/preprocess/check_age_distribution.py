# emotion_recognition/src/preprocess/check_generation_distribution.py

from pathlib import Path
import json
from collections import Counter
import pandas as pd

RAW_ROOT = Path(r"emotion_recognition\data\raw")
OUTPUT_DIR = Path(r"emotion_recognition\data\processed\eda")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

json_files = []
for p in RAW_ROOT.rglob("*_interpolation.json"):
    if p.name.startswith("._"):
        continue

    expected_name = f"{p.parent.name}_interpolation.json"
    if p.name == expected_name:
        json_files.append(p)

print(f"[INFO] 사용할 JSON 파일 수: {len(json_files)}")

rows = []
generation_counter = Counter()
emotion_counter = Counter()

for json_path in json_files:
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"[SKIP] {json_path} - {e}")
        continue

    for shot in data.get("shot_infos", []):
        image_folder = shot.get("image_folder")

        for visual in shot.get("visual_infos", []):
            image_id = visual.get("image_id")
            frame_id = visual.get("frame_id")

            for person in visual.get("persons", []):
                person_id = person.get("person_id")
                person_info = person.get("person_info", {})

                generation = person_info.get("generation")
                emotion = person_info.get("emotion")

                generation_counter[generation] += 1

                if isinstance(emotion, dict) and emotion:
                    # 가장 점수가 높은 감정 하나를 대표 감정으로 사용
                    main_emotion = max(emotion, key=emotion.get)
                    emotion_counter[main_emotion] += 1
                else:
                    main_emotion = None

                rows.append({
                    "json_path": str(json_path),
                    "image_folder": image_folder,
                    "image_id": image_id,
                    "frame_id": frame_id,
                    "person_id": person_id,
                    "generation": generation,
                    "main_emotion": main_emotion,
                    "emotion_raw": emotion,
                })

df = pd.DataFrame(rows)
save_path = OUTPUT_DIR / "generation_distribution_detail.csv"
df.to_csv(save_path, index=False, encoding="utf-8-sig")

print("================================")
print(f"[DONE] person row 수: {len(df)}")
print(f"[DONE] 저장 위치: {save_path}")
print("================================")

print("\n[GENERATION 분포]")
for k, v in generation_counter.most_common():
    print(f"{k}: {v}")

print("\n[60대 이상 후보 개수]")
over60_generations = ["60's", "70's", "80's", "90's"]
over60_count = sum(generation_counter[g] for g in over60_generations)
print(over60_count)

print("\n[대표 감정 분포]")
for k, v in emotion_counter.most_common():
    print(f"{k}: {v}")
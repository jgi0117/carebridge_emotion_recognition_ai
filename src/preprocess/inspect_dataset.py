from pathlib import Path
import zipfile
import json
import pandas as pd

# =========================================================
# 0. 경로 설정
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "raw"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_AGE = 60


# =========================================================
# 1. 유틸 함수
# =========================================================

def fix_zip_korean_name(name: str):
    try:
        return name.encode("cp437").decode("cp949")
    except Exception:
        return name


def get_emotion(zip_path: Path):
    parts = zip_path.stem.split("_")
    return parts[1] if len(parts) >= 2 else "unknown"


def load_label_items(label_zip: Path):
    ann_items = []

    with zipfile.ZipFile(label_zip, "r") as zf:
        json_files = [n for n in zf.namelist() if n.lower().endswith(".json")]

        for jf in json_files:
            with zf.open(jf) as f:
                data = json.load(f)

            if isinstance(data, list):
                ann_items.extend(data)
            elif isinstance(data, dict):
                ann_items.append(data)

    return ann_items


def collect_zip_image_names(source_zip: Path):
    zip_image_infos = []

    with zipfile.ZipFile(source_zip, "r") as zf:
        for member in zf.namelist():
            if Path(member).suffix.lower() in IMAGE_EXTS:
                raw_basename = Path(member).name
                fixed_basename = fix_zip_korean_name(raw_basename)

                zip_image_infos.append({
                    "zip_path": member,
                    "raw_basename": raw_basename,
                    "fixed_basename": fixed_basename,
                })

    return zip_image_infos


# =========================================================
# 2. 전체 zip 자동 탐색
# =========================================================

label_zips = sorted(DATA_DIR.glob("*라벨*EMOIMG*_TRAIN.zip"))
source_zips = sorted(DATA_DIR.glob("*원천*EMOIMG*_TRAIN*.zip"))

print(f"[DATA_DIR] {DATA_DIR}")
print(f"[라벨 zip 개수] {len(label_zips)}")
print(f"[원천 zip 개수] {len(source_zips)}")

print("\n[현재 원천 zip 목록]")
for z in source_zips:
    print(" -", z.name)


# =========================================================
# 3. 라벨 zip별 매칭 확인
# =========================================================

for label_zip in label_zips:
    emotion = get_emotion(label_zip)

    print("\n" + "=" * 80)
    print(f"[LABEL] {emotion}")
    print(f"[LABEL ZIP] {label_zip.name}")

    ann_items = load_label_items(label_zip)

    ann_filenames = [
        item["filename"]
        for item in ann_items
        if item.get("filename")
    ]

    ann_name_set = set(ann_filenames)

    over60_filenames = set()
    under60_filenames = set()
    ann_ages = []

    for item in ann_items:
        try:
            age = int(item.get("age", -1))
            ann_ages.append(age)
        except Exception:
            continue

        filename = item.get("filename")
        if not filename:
            continue

        if age >= MIN_AGE:
            over60_filenames.add(filename)
        else:
            under60_filenames.add(filename)

    print(f"\nannotation 전체 filename 수 : {len(ann_name_set)}")
    print(f"{MIN_AGE}세 미만 filename 수       : {len(under60_filenames)}")
    print(f"{MIN_AGE}세 이상 filename 수      : {len(over60_filenames)}")

    matched_source_zips = [
        z for z in source_zips
        if f"EMOIMG_{emotion}_TRAIN" in z.name
    ]

    print(f"\n[현재 다운로드된 {emotion} 원천 zip 수] {len(matched_source_zips)}")
    for z in matched_source_zips:
        print(" -", z.name)

    if len(matched_source_zips) == 0:
        print(f"[SKIP] 현재 {emotion} 원천 zip이 없습니다.")
        continue

    total_zip_fixed_set = set()

    for source_zip in matched_source_zips:
        print("\n" + "-" * 80)
        print(f"[SOURCE ZIP] {source_zip.name}")

        zip_image_infos = collect_zip_image_names(source_zip)
        zip_fixed_set = {info["fixed_basename"] for info in zip_image_infos}
        total_zip_fixed_set.update(zip_fixed_set)

        matched_all = ann_name_set & zip_fixed_set
        matched_under60 = under60_filenames & zip_fixed_set
        matched_over60 = over60_filenames & zip_fixed_set

        print(f"zip 이미지 수                  : {len(zip_fixed_set)}")
        print(f"전체 annotation 매칭 수         : {len(matched_all)}")
        print(f"{MIN_AGE}세 미만 annotation 매칭 수  : {len(matched_under60)}")
        print(f"{MIN_AGE}세 이상 annotation 매칭 수 : {len(matched_over60)}")

        print("\n[zip 내부 파일명 복원 샘플]")
        for info in zip_image_infos[:3]:
            print("RAW  :", info["raw_basename"])
            print("FIXED:", info["fixed_basename"])
            print("-" * 60)

        print("\n[전체 매칭 샘플]")
        for name in list(matched_all)[:5]:
            print(" -", name)

        print(f"\n[{MIN_AGE}세 이상 매칭 샘플]")
        for name in list(matched_over60)[:5]:
            print(" -", name)

    # =========================================================
    # 4. 감정 단위 누적 결과
    # =========================================================

    total_matched_all = ann_name_set & total_zip_fixed_set
    total_matched_under60 = under60_filenames & total_zip_fixed_set
    total_matched_over60 = over60_filenames & total_zip_fixed_set

    print("\n" + "-" * 80)
    print(f"[{emotion} 누적 매칭 결과]")
    print(f"다운로드된 원천 zip 전체 이미지 수       : {len(total_zip_fixed_set)}")
    print(f"전체 annotation 누적 매칭 수            : {len(total_matched_all)}")
    print(f"{MIN_AGE}세 미만 annotation 누적 매칭 수 : {len(total_matched_under60)}")
    print(f"{MIN_AGE}세 이상 annotation 누적 매칭 수: {len(total_matched_over60)}")

    print(f"\n전체 annotation 중 아직 없는 이미지 수  : {len(ann_name_set - total_zip_fixed_set)}")
    print(f"{MIN_AGE}세 이상 중 아직 없는 이미지 수 : {len(over60_filenames - total_zip_fixed_set)}")

    # =========================================================
    # 5. 연령 분포 출력
    # =========================================================

    if len(ann_ages) > 0:
        age_df = pd.DataFrame({"age": ann_ages})

        print("\n[연령별 개수]")
        print(age_df["age"].value_counts().sort_index())

        age_group_counts = pd.Series({
            f"Under {MIN_AGE}": (age_df["age"] < MIN_AGE).sum(),
            f"{MIN_AGE} and Over": (age_df["age"] >= MIN_AGE).sum()
        })

        print(f"\n[{MIN_AGE}세 이상 / 미만 개수]")
        print(age_group_counts)

print("\n전체 inspect 완료")
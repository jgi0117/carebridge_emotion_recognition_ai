from pathlib import Path
import zipfile
import json
import shutil

# =========================================================
# 0. 경로 설정
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "over60_dataset"

IMAGE_OUT_DIR = OUTPUT_DIR / "images"
LABEL_OUT_DIR = OUTPUT_DIR / "labels"

MIN_AGE = 60
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

IMAGE_OUT_DIR.mkdir(parents=True, exist_ok=True)
LABEL_OUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 1. 유틸 함수
# =========================================================

def fix_zip_korean_name(name: str):
    """
    zip 내부 한글 파일명 깨짐 복원
    예: ┐⌐_20_▒Γ╗▌ -> 여_20_기쁨
    """
    try:
        return name.encode("cp437").decode("cp949")
    except Exception:
        return name


def get_emotion(zip_path: Path):
    """
    예:
    [라벨]EMOIMG_기쁨_TRAIN.zip
    [원천]EMOIMG_기쁨_TRAIN_01.zip
    [원천]EMOIMG_기쁨_TRAIN_02.zip
    """
    parts = zip_path.stem.split("_")
    return parts[1] if len(parts) >= 2 else "unknown"


# =========================================================
# 2. 라벨 zip 읽기 + 60세 이상 필터링
# =========================================================

def load_and_filter_label(label_zip: Path):
    items = []

    with zipfile.ZipFile(label_zip, "r") as zf:
        json_files = [
            n for n in zf.namelist()
            if n.lower().endswith(".json")
        ]

        for jf in json_files:
            with zf.open(jf) as f:
                data = json.load(f)

            if isinstance(data, list):
                items.extend(data)
            elif isinstance(data, dict):
                items.append(data)

    filtered = []

    for item in items:
        try:
            age = int(item.get("age", -1))
        except Exception:
            continue

        if age >= MIN_AGE:
            filtered.append(item)

    return filtered


# =========================================================
# 3. 원천 zip에서 필요한 이미지만 추출
# =========================================================

def extract_images(source_zip: Path, target_filenames: set, emotion: str):
    out_dir = IMAGE_OUT_DIR / emotion
    out_dir.mkdir(parents=True, exist_ok=True)

    extracted = 0
    matched_count = 0

    with zipfile.ZipFile(source_zip, "r") as zf:
        image_members = [
            m for m in zf.namelist()
            if Path(m).suffix.lower() in IMAGE_EXTS
        ]

        print(f"   [ZIP 내부 이미지 수] {len(image_members)}")

        for member in image_members:
            raw_filename = Path(member).name
            fixed_filename = fix_zip_korean_name(raw_filename)

            if fixed_filename not in target_filenames:
                continue

            matched_count += 1

            out_path = out_dir / fixed_filename

            if out_path.exists():
                continue

            with zf.open(member) as src, open(out_path, "wb") as dst:
                shutil.copyfileobj(src, dst)

            extracted += 1

    print(f"   [매칭된 이미지 수] {matched_count}")
    print(f"   [새로 추출된 이미지 수] {extracted}")

    return extracted, matched_count


# =========================================================
# 4. 전체 실행
# =========================================================

def main():
    print(f"[PROJECT_ROOT] {PROJECT_ROOT}")
    print(f"[DATA_DIR] {DATA_DIR}")
    print(f"[OUTPUT_DIR] {OUTPUT_DIR}")

    label_zips = sorted(DATA_DIR.glob("*라벨*EMOIMG*_TRAIN.zip"))
    source_zips = sorted(DATA_DIR.glob("*원천*EMOIMG*_TRAIN*.zip"))

    print(f"\n[라벨 zip 개수] {len(label_zips)}")
    print(f"[원천 zip 개수] {len(source_zips)}")

    for label_zip in label_zips:
        emotion = get_emotion(label_zip)

        print("\n" + "=" * 80)
        print(f"[START] {emotion}")
        print(f"[LABEL ZIP] {label_zip.name}")

        filtered = load_and_filter_label(label_zip)

        print(f"[60세 이상 데이터 수] {len(filtered)}")

        if len(filtered) == 0:
            print("[SKIP] 60세 이상 데이터 없음")
            continue

        target_filenames = {
            item["filename"]
            for item in filtered
            if item.get("filename")
        }

        print(f"[추출 대상 filename 수] {len(target_filenames)}")

        matched_source_zips = [
            z for z in source_zips
            if f"EMOIMG_{emotion}_TRAIN" in z.name
        ]

        print(f"[매칭된 원천 zip] {len(matched_source_zips)}개")

        if len(matched_source_zips) == 0:
            print("[WARNING] 현재 다운로드된 원천 zip 없음. 나중에 zip 추가 후 다시 실행하면 됩니다.")
            continue

        total_extracted = 0
        total_matched = 0

        for source_zip in matched_source_zips:
            print(f"\n[EXTRACT] {source_zip.name}")

            extracted, matched_count = extract_images(
                source_zip=source_zip,
                target_filenames=target_filenames,
                emotion=emotion
            )

            total_extracted += extracted
            total_matched += matched_count

        print(f"\n[DONE] {emotion}")
        print(f"[총 매칭 이미지 수] {total_matched}")
        print(f"[총 새로 추출 이미지 수] {total_extracted}")

        # 실제로 존재하는 이미지 기준으로 라벨 재구성
        extracted_image_dir = IMAGE_OUT_DIR / emotion
        extracted_filenames = {
            p.name for p in extracted_image_dir.glob("*")
            if p.suffix.lower() in IMAGE_EXTS
        }

        final_filtered = [
            item for item in filtered
            if item.get("filename") in extracted_filenames
        ]

        label_out_path = LABEL_OUT_DIR / f"{emotion}_over60.json"

        with open(label_out_path, "w", encoding="utf-8") as f:
            json.dump(final_filtered, f, ensure_ascii=False, indent=2)

        print(f"[SAVE LABEL] {label_out_path}")
        print(f"[최종 저장 라벨 수] {len(final_filtered)}")

        if len(final_filtered) == 0:
            print("[WARNING] 추출된 이미지와 매칭되는 라벨이 없습니다.")

    print("\n전체 완료")


if __name__ == "__main__":
    main()
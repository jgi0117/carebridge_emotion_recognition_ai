# CareBridge Emotion Recognition AI

CareBridge Emotion Recognition AI는 시니어 케어 서비스 CareBridge의 얼굴 감정 인식 모듈입니다. 입력 이미지에서 얼굴을 감지하고, 얼굴 영역을 crop한 뒤, MobileNetV3 기반 이미지 분류 모델로 시니어 사용자의 표정 감정을 분류합니다.

이 저장소에는 감정 인식 모듈의 소스 코드와 의존성 파일만 포함합니다. 학습 데이터, 모델 가중치, 생성 데이터셋, 얼굴 샘플 이미지는 저장소에 포함하지 않습니다.

## 주요 기능

이 모듈은 60대 이상 얼굴 감정 데이터셋을 구성하고, MobileNetV3 분류기를 학습하며, 명령행 스크립트 또는 Gradio 데모를 통해 추론 기능을 제공합니다.

추론 흐름은 얼굴 감지와 감정 분류를 결합합니다.

1. 입력 이미지를 불러옵니다.
2. MediaPipe face detection으로 주요 얼굴을 감지합니다.
3. 얼굴 bounding box를 여유 있게 확장해 crop합니다.
4. crop된 얼굴 이미지를 MobileNetV3 입력 크기에 맞게 resize 및 normalize합니다.
5. PyTorch 모델로 감정 분류를 수행합니다.
6. 가장 높은 감정 클래스와 전체 클래스별 확률 분포를 반환합니다.

## 동작 방식

학습은 PyTorch와 TorchVision을 사용합니다. MobileNetV3 구조를 기반으로 마지막 classification layer를 대상 감정 클래스 수에 맞게 교체한 뒤, 로컬에 준비한 라벨링 얼굴 crop 데이터로 학습합니다.

추론에서는 OpenCV로 이미지 색상 변환을 처리하고, MediaPipe로 얼굴을 감지하며, Pillow로 결과 이미지를 그립니다. Gradio를 통해 로컬 인터랙티브 UI도 제공합니다.

## 프로젝트 구조

```text
src/
  preprocess/
    build_over60_dataset.py      로컬 원본 파일 기반 데이터셋 생성
    build_over60_dataset_2.py    데이터셋 생성 변형 스크립트
    check_age_distribution.py    나이 분포 확인
    inspect_dataset.py           데이터셋 점검 도구
  train/
    train_emotion_classifier.py
    train_emotion_classifier_v2.py
    train_emotion_classifier_v3.py
  inference/
    predict_emotion.py           명령행 추론
    gradio_emotion_app.py        Gradio 데모 앱
requirements.txt
```

## 환경 설정

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 학습

로컬 학습 데이터를 `data/` 아래에 둔 뒤, 데이터셋 준비 및 학습 스크립트를 실행합니다.

```powershell
python src\preprocess\build_over60_dataset.py
python src\train\train_emotion_classifier_v3.py
```

생성 데이터셋, 로그, 학습된 가중치는 `data/`, `output/` 등 Git에서 제외되는 로컬 디렉터리에 저장됩니다.

## 추론

명령행 추론:

```powershell
python src\inference\predict_emotion.py --image path\to\image.jpg
```

Gradio 실행:

```powershell
python src\inference\gradio_emotion_app.py
```

## 저장소 정책

다음 항목은 의도적으로 Git에 포함하지 않습니다.

- 원본 및 전처리 얼굴 데이터셋
- `.pt`, `.pth` 등 학습된 모델 가중치
- 실험 결과 및 로그
- 사람 얼굴이 포함된 샘플 이미지 또는 스크린샷
- 로컬 가상환경

## 라이선스

이 프로젝트는 Apache License 2.0을 따릅니다. 자세한 내용은 `LICENSE`와 `NOTICE`를 참고하세요.

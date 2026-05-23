# CareBridge Emotion Recognition AI

CareBridge Emotion Recognition AI is the facial emotion recognition module for the CareBridge senior care service. It detects a face from an input image, crops the face region, and classifies the senior user's facial emotion with a MobileNetV3-based image classifier.

This repository contains only the source code and dependency manifest for the emotion recognition module. Training data, model weights, generated datasets, and sample face images are intentionally excluded.

## What It Does

The module prepares an over-60 facial emotion dataset, trains a MobileNetV3 classifier, and provides inference through a command-line script or Gradio demo.

The inference flow combines face detection with emotion classification:

1. Load an input image.
2. Detect the most relevant face using MediaPipe face detection.
3. Expand and crop the face bounding box.
4. Resize and normalize the crop for MobileNetV3.
5. Run emotion classification with PyTorch.
6. Return the top emotion and class probability distribution.

## Mechanism

Training uses PyTorch and TorchVision. The classifier starts from a MobileNetV3 architecture, replaces the final classification layer with the target emotion class count, and trains on local labeled face crops.

Inference uses OpenCV for image color conversion, MediaPipe for face detection, Pillow for result rendering, and Gradio for an interactive local UI.

## Project Structure

```text
src/
  preprocess/
    build_over60_dataset.py      Build dataset from local raw files
    build_over60_dataset_2.py    Dataset build variant
    check_age_distribution.py    Inspect age distribution
    inspect_dataset.py           Dataset inspection helper
  train/
    train_emotion_classifier.py
    train_emotion_classifier_v2.py
    train_emotion_classifier_v3.py
  inference/
    predict_emotion.py           Command-line inference
    gradio_emotion_app.py        Gradio demo app
requirements.txt
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Training

Place local training data under `data/`, then run the dataset preparation and training scripts as needed:

```powershell
python src\preprocess\build_over60_dataset.py
python src\train\train_emotion_classifier_v3.py
```

Generated datasets, logs, and trained weights are written under ignored local directories such as `data/` and `output/`.

## Inference

Command-line prediction:

```powershell
python src\inference\predict_emotion.py --image path\to\image.jpg
```

Gradio:

```powershell
python src\inference\gradio_emotion_app.py
```

## Repository Policy

The following artifacts are intentionally not tracked:

- raw and processed face datasets
- trained model weights such as `.pt` and `.pth`
- generated experiment outputs and logs
- sample images or screenshots containing people
- local virtual environments

## License

Licensed under the Apache License, Version 2.0. See `LICENSE` and `NOTICE`.

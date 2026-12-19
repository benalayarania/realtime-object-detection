# Real-Time Object Detection with YOLOv8 + OpenCV Dashboard

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benalayarania/realtime-object-detection/blob/main/notebooks/train_colab.ipynb)

An end-to-end machine learning project:

1. **Data** – [Face Mask Detection](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection) dataset from Kaggle (853 images, PASCAL VOC annotations)
2. **Preprocessing** – VOC XML → YOLO format, train/val/test split (`src/prepare_dataset.py`)
3. **Training** – YOLOv8 transfer learning on a free Google Colab GPU (`notebooks/train_colab.ipynb`)
4. **Real-time inference** – live OpenCV dashboard on webcam or video (`src/dashboard.py`)

Classes: `with_mask`, `without_mask`, `mask_weared_incorrect`

## Dashboard

```
┌──────────────────────────────────────┬────────────────────────┐
│                                      │ DETECTION DASHBOARD    │
│   live video + bounding boxes        │ [FPS] [Latency]        │
│                                      │ [Objects] [Conf]       │
│                                      │ Objects in frame ▇▇▇▂  │
│                                      │ FPS history  ~~~~~     │
│                                      │ Session detections     │
│                                      │ ● LIVE                 │
└──────────────────────────────────────┴────────────────────────┘
```

- Live FPS and inference latency
- Per-class object counts (bar chart) and running session totals
- FPS history graph
- Confidence threshold slider (trackbar)
- Keys: `q` quit · `p` pause · `s` screenshot · `r` record to MP4 (saved in `outputs/`)

## Project structure

```
├── notebooks/train_colab.ipynb   # Kaggle download → preprocessing → training → evaluation
├── src/prepare_dataset.py        # VOC → YOLO converter + split + data.yaml
├── src/dashboard.py              # real-time OpenCV dashboard
├── models/                       # put trained best.pt here
├── outputs/                      # screenshots, recordings, training plots
└── requirements.txt
```

## 1. Train on Google Colab

1. Click the **Open in Colab** badge above.
2. `Runtime → Change runtime type → T4 GPU`.
3. No Kaggle key needed: the notebook downloads the public dataset with `kagglehub`.
4. `Runtime → Run all`. Training takes about 10–15 minutes.
5. The last cells download `best.pt` (or push it straight to this repo with a `GITHUB_TOKEN` secret).

## 2. Run the dashboard locally

```bash
git clone https://github.com/benalayarania/realtime-object-detection.git
cd realtime-object-detection
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt

# the trained model is already in models/best.pt
python src/dashboard.py                      # webcam
python src/dashboard.py --source video.mp4   # video file
python src/dashboard.py --conf 0.5 --width 1280
```

No trained model yet? The dashboard falls back to the pretrained COCO `yolov8n.pt` (80 everyday object classes), so you can try it right away.

## Using another Kaggle dataset

Any dataset in YOLO format works: point `--data` in the training cell to its `data.yaml`.
For PASCAL VOC datasets, edit `CLASSES` in `src/prepare_dataset.py`.

## Tech stack

Python · Ultralytics YOLOv8 · PyTorch · OpenCV · Kaggle API · Google Colab

## Results

Trained on Colab (Tesla T4, YOLOv8n, 60 epochs, ~15 min).

| Split | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Validation (127 images) | 0.854 | 0.839 | 0.877 | 0.617 |
| Test (42 unseen images) | 0.955 | 0.690 | 0.810 | 0.572 |

Per class (validation mAP50): `with_mask` 0.968 · `without_mask` 0.859 · `mask_weared_incorrect` 0.803

CPU speed (Intel i7-1165G7): ~97 ms per frame (≈10 FPS); GPU (T4): ~6 ms per frame.

![Dashboard](outputs/dashboard_demo.png)

| Confusion matrix (test) | Precision–Recall curve (test) |
|---|---|
| ![Confusion matrix](outputs/confusion_matrix.svg) | ![PR curve](outputs/pr_curve.svg) |

![Test predictions](outputs/test_predictions.jpg)

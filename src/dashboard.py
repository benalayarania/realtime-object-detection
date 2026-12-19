"""
Real-time object detection dashboard built with OpenCV + Ultralytics YOLO.

Left  : live video with bounding boxes
Right : dashboard panel (FPS, latency, per-class counts, FPS history, controls)

Usage:
    python src/dashboard.py                          # webcam 0, models/best.pt
    python src/dashboard.py --source video.mp4       # video file
    python src/dashboard.py --model yolov8n.pt       # any YOLO model (COCO demo)

Keys:  q / ESC quit   p pause   s screenshot   r start/stop recording
Trackbar "Confidence %" changes the detection threshold live.
"""
import argparse
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
WIN = "Real-Time Object Detection Dashboard"
PANEL_W = 340
BG = (32, 28, 24)
FG = (235, 235, 235)
MUTED = (150, 150, 150)
ACCENT = (80, 200, 120)
# fixed, distinct BGR colours per class id
PALETTE = [(80, 200, 120), (60, 60, 230), (0, 170, 255), (230, 160, 60),
           (200, 90, 200), (90, 210, 210), (150, 120, 255), (120, 180, 60)]


def color(cls_id: int):
    return PALETTE[cls_id % len(PALETTE)]


def parse_args():
    ap = argparse.ArgumentParser()
    default_model = ROOT / "models" / "best.pt"
    ap.add_argument("--model", default=str(default_model) if default_model.exists() else "yolov8n.pt",
                    help="path to trained weights (falls back to COCO yolov8n.pt)")
    ap.add_argument("--source", default="0", help="webcam index, video file or stream URL")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--width", type=int, default=960, help="display width of the video area")
    return ap.parse_args()


def put(img, text, org, scale=0.55, col=FG, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)


def draw_boxes(frame, result, names):
    counts = Counter()
    if result.boxes is None:
        return counts
    for box, cls, conf in zip(result.boxes.xyxy.cpu().numpy().astype(int),
                              result.boxes.cls.cpu().numpy().astype(int),
                              result.boxes.conf.cpu().numpy()):
        x1, y1, x2, y2 = box
        c = color(cls)
        label = f"{names[cls]} {conf:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), c, -1)
        put(frame, label, (x1 + 3, y1 - 5), 0.5, (0, 0, 0))
        counts[cls] += 1
    return counts


def draw_panel(h, names, counts, fps, latency_ms, fps_hist, conf, recording, paused, totals):
    p = np.full((h, PANEL_W, 3), BG, np.uint8)
    y = 36
    put(p, "DETECTION DASHBOARD", (16, y), 0.65, FG, 2)
    y += 14
    cv2.line(p, (16, y), (PANEL_W - 16, y), (70, 70, 70), 1)

    # KPI tiles
    y += 14
    tiles = [("FPS", f"{fps:4.1f}"), ("Latency", f"{latency_ms:4.0f} ms"),
             ("Objects", str(sum(counts.values()))), ("Conf", f"{conf:.2f}")]
    tw = (PANEL_W - 16 * 2 - 10) // 2
    for i, (k, v) in enumerate(tiles):
        tx = 16 + (i % 2) * (tw + 10)
        ty = y + (i // 2) * 66
        cv2.rectangle(p, (tx, ty), (tx + tw, ty + 56), (48, 44, 40), -1)
        put(p, k, (tx + 10, ty + 20), 0.45, MUTED)
        put(p, v, (tx + 10, ty + 46), 0.7, FG, 2)
    y += 2 * 66 + 18

    # per-class bars (current frame)
    put(p, "Objects in frame", (16, y), 0.5, MUTED)
    y += 10
    max_c = max([1] + list(counts.values()))
    max_bars = min(8, max(3, (h - 450) // 26))  # fit the panel height
    shown = sorted(names.keys(), key=lambda k: -counts.get(k, 0))[:max_bars]
    for cid in shown:
        y += 26
        n = counts.get(cid, 0)
        put(p, names[cid][:18], (16, y), 0.45, FG)
        bx, bw = 170, PANEL_W - 170 - 50
        cv2.rectangle(p, (bx, y - 12), (bx + bw, y + 2), (55, 50, 46), -1)
        if n:
            cv2.rectangle(p, (bx, y - 12), (bx + int(bw * n / max_c), y + 2), color(cid), -1)
        put(p, str(n), (PANEL_W - 40, y), 0.45, FG)

    # FPS history sparkline
    y += 34
    put(p, "FPS history", (16, y), 0.5, MUTED)
    y += 8
    gh, gx0, gx1 = 60, 16, PANEL_W - 16
    cv2.rectangle(p, (gx0, y), (gx1, y + gh), (48, 44, 40), -1)
    if len(fps_hist) > 1:
        top = max(max(fps_hist), 1)
        pts = [(int(gx0 + i * (gx1 - gx0) / (fps_hist.maxlen - 1)),
                int(y + gh - 4 - (v / top) * (gh - 8))) for i, v in enumerate(fps_hist)]
        cv2.polylines(p, [np.array(pts, np.int32)], False, ACCENT, 2, cv2.LINE_AA)
    y += gh + 26

    # session totals
    put(p, "Session detections", (16, y), 0.5, MUTED)
    for cid, n in totals.most_common(3):
        y += 22
        put(p, f"{names[cid][:20]}: {n}", (16, y), 0.45, FG)

    # status + key help at bottom
    status = "PAUSED" if paused else ("REC" if recording else "LIVE")
    scol = (0, 200, 255) if paused else ((40, 40, 230) if recording else ACCENT)
    cv2.circle(p, (24, h - 52), 6, scol, -1)
    put(p, status, (38, h - 47), 0.5, scol, 2)
    put(p, "q quit  p pause  s snap  r rec", (16, h - 20), 0.45, MUTED)
    return p


def main():
    args = parse_args()
    print(f"Loading model: {args.model}")
    model = YOLO(args.model)
    names = model.names

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source: {args.source}")

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.createTrackbar("Confidence %", WIN, int(args.conf * 100), 95, lambda v: None)
    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)

    fps_hist = deque(maxlen=60)
    totals = Counter()
    writer, paused, canvas, fps = None, False, None, 0.0
    prev = time.time()

    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            scale = args.width / frame.shape[1]
            frame = cv2.resize(frame, (args.width, int(frame.shape[0] * scale)))

            try:
                conf = max(cv2.getTrackbarPos("Confidence %", WIN), 1) / 100
            except cv2.error:  # window not ready yet, or closed by the user
                if canvas is not None:
                    break
                conf = args.conf
            t0 = time.time()
            result = model.predict(frame, conf=conf, imgsz=args.imgsz, verbose=False)[0]
            latency = (time.time() - t0) * 1000
            counts = draw_boxes(frame, result, names)
            totals.update(counts)

            now = time.time()
            fps = 0.9 * fps + 0.1 * (1 / max(now - prev, 1e-6)) if fps else 1 / max(now - prev, 1e-6)
            prev = now
            fps_hist.append(fps)

            panel = draw_panel(frame.shape[0], names, counts, fps, latency, fps_hist,
                               conf, writer is not None, paused, totals)
            canvas = np.hstack([frame, panel])
            if writer is not None:
                writer.write(canvas)
        else:
            prev = time.time()

        cv2.imshow(WIN, canvas)
        key = cv2.waitKey(1) & 0xFF
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:  # closed with the X button
            break
        if key in (ord("q"), 27):
            break
        if key == ord("p"):
            paused = not paused
        if key == ord("s") and canvas is not None:
            path = out_dir / f"snap_{datetime.now():%Y%m%d_%H%M%S}.png"
            cv2.imwrite(str(path), canvas)
            print("Saved", path)
        if key == ord("r") and canvas is not None:
            if writer is None:
                path = out_dir / f"rec_{datetime.now():%Y%m%d_%H%M%S}.mp4"
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20,
                                         (canvas.shape[1], canvas.shape[0]))
                print("Recording to", path)
            else:
                writer.release()
                writer = None
                print("Recording stopped")

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

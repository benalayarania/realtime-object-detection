"""
Convert the Kaggle "Face Mask Detection" dataset (PASCAL VOC XML) into YOLO format.

Kaggle dataset: https://www.kaggle.com/datasets/andrewmvd/face-mask-detection
Layout after download/unzip:
    <raw_dir>/images/*.png
    <raw_dir>/annotations/*.xml

Output layout (what Ultralytics YOLO expects):
    <out_dir>/images/{train,val,test}/*.png
    <out_dir>/labels/{train,val,test}/*.txt
    <out_dir>/data.yaml

Usage:
    python src/prepare_dataset.py --raw /content/raw --out /content/dataset
"""
import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

CLASSES = ["with_mask", "without_mask", "mask_weared_incorrect"]


def voc_to_yolo(xml_path: Path):
    """Return (image_filename, list of YOLO label lines) for one VOC xml file."""
    root = ET.parse(xml_path).getroot()
    filename = root.findtext("filename")
    size = root.find("size")
    w, h = float(size.findtext("width")), float(size.findtext("height"))
    lines = []
    for obj in root.iter("object"):
        name = obj.findtext("name")
        if name not in CLASSES:
            continue
        bb = obj.find("bndbox")
        xmin, ymin = float(bb.findtext("xmin")), float(bb.findtext("ymin"))
        xmax, ymax = float(bb.findtext("xmax")), float(bb.findtext("ymax"))
        # clip to image and normalise
        xmin, xmax = max(0, xmin), min(w, xmax)
        ymin, ymax = max(0, ymin), min(h, ymax)
        if xmax <= xmin or ymax <= ymin:
            continue
        cx, cy = (xmin + xmax) / 2 / w, (ymin + ymax) / 2 / h
        bw, bh = (xmax - xmin) / w, (ymax - ymin) / h
        lines.append(f"{CLASSES.index(name)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return filename, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="folder with images/ and annotations/")
    ap.add_argument("--out", required=True, help="output folder for YOLO dataset")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw, out = Path(args.raw), Path(args.out)
    xmls = sorted((raw / "annotations").glob("*.xml"))
    if not xmls:
        raise SystemExit(f"No XML annotations found in {raw / 'annotations'}")

    random.Random(args.seed).shuffle(xmls)
    n = len(xmls)
    n_test, n_val = int(n * args.test), int(n * args.val)
    splits = {
        "test": xmls[:n_test],
        "val": xmls[n_test:n_test + n_val],
        "train": xmls[n_test + n_val:],
    }

    counts = Counter()
    for split, files in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for xml in files:
            filename, lines = voc_to_yolo(xml)
            img = raw / "images" / filename
            if not img.exists():
                img = raw / "images" / (xml.stem + ".png")
            if not img.exists():
                continue
            shutil.copy2(img, out / "images" / split / img.name)
            (out / "labels" / split / (img.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
            for l in lines:
                counts[CLASSES[int(l.split()[0])]] += 1
        print(f"{split:5s}: {len(files)} images")

    yaml = (
        f"path: {out.resolve().as_posix()}\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        f"nc: {len(CLASSES)}\n"
        "names: [" + ", ".join(f"'{c}'" for c in CLASSES) + "]\n"
    )
    (out / "data.yaml").write_text(yaml)
    print("Boxes per class:", dict(counts))
    print("Wrote", out / "data.yaml")


if __name__ == "__main__":
    main()

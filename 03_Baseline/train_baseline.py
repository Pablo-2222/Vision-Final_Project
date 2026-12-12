"""Baseline training script for VisDrone2019-DET using YOLO11n."""

import argparse
from pathlib import Path
import yaml
from ultralytics import YOLO

# Parse basic paths and training hyperparameters
parser = argparse.ArgumentParser()
parser.add_argument("--data-dir", type=Path, default=Path("../data/ready"))
parser.add_argument("--project", type=Path, default=Path("runs"))
parser.add_argument("--model", type=str, default="yolo11n.pt")
parser.add_argument("--epochs", type=int, default=50)
parser.add_argument("--imgsz", type=int, default=640)
parser.add_argument("--batch", type=int, default=32)
args = parser.parse_args()

# Make sure visdrone.yaml uses the absolute path to the dataset folder
data_dir = args.data_dir.resolve()
with open(data_dir / "visdrone.yaml", "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

cfg["path"] = str(data_dir)
run_yaml = data_dir / "visdrone_run.yaml"
with open(run_yaml, "w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)

# Load pretrained model and fine-tune with standard preprocessing (resize to 640 and 0-1 scaling)
model = YOLO(args.model)
results = model.train(
    data=str(run_yaml),
    epochs=args.epochs,
    patience=10,
    imgsz=args.imgsz,
    batch=args.batch,
    workers=8,
    cache="disk",
    amp=True,
    seed=42,
    project=str(args.project.resolve()),
    name="yolo11n_640_baseline",
    exist_ok=True,
    hsv_h=0.0,
    hsv_s=0.0,
    hsv_v=0.0,
    translate=0.0,
    scale=0.0,
    fliplr=0.0,
    mosaic=0.0,
    erasing=0.0,
    auto_augment="",
)

print("Done! Best weights saved at:", Path(results.save_dir) / "weights" / "best.pt")

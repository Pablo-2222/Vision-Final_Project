"""Baseline validation script for VisDrone2019-DET."""

import argparse
import json
from pathlib import Path
import pandas as pd
import yaml
from ultralytics import YOLO

# Parse paths and validation settings
parser = argparse.ArgumentParser()
parser.add_argument("--weights", type=Path, default=Path("runs/yolo11n_640_baseline/weights/best.pt"))
parser.add_argument("--data-dir", type=Path, default=Path("../data/ready"))
parser.add_argument("--out-dir", type=Path, default=Path("results"))
parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
parser.add_argument("--imgsz", type=int, default=640)
parser.add_argument("--batch", type=int, default=32)
args = parser.parse_args()

data_dir = args.data_dir.resolve()
out_dir = args.out_dir.resolve()
out_dir.mkdir(parents=True, exist_ok=True)

# Make sure visdrone.yaml uses the absolute path to the dataset folder
with open(data_dir / "visdrone.yaml", "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

cfg["path"] = str(data_dir)
run_yaml = data_dir / "visdrone_run.yaml"
with open(run_yaml, "w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)

# Run validation (saves confusion matrix, PR curves, and batch predictions automatically)
model = YOLO(str(args.weights))
metrics = model.val(
    data=str(run_yaml),
    split=args.split,
    imgsz=args.imgsz,
    batch=args.batch,
    plots=True,
    project=str(out_dir),
    name=f"{args.split}_plots",
    exist_ok=True,
)

# Build per-class AP table
names = cfg["names"]
rows = []
for i, cid in enumerate(sorted(names)):
    rows.append({
        "class_id": cid,
        "class_name": names[cid],
        "AP50": round(float(metrics.box.ap50[i]), 4),
        "AP50_95": round(float(metrics.box.ap[i]), 4),
    })

df_cls = pd.DataFrame(rows)
df_cls.to_csv(out_dir / f"{args.split}_per_class_metrics.csv", index=False)

# Save overall metrics summary
summary = {
    "split": args.split,
    "imgsz": args.imgsz,
    "mAP50_95": round(float(metrics.box.map), 4),
    "mAP50": round(float(metrics.box.map50), 4),
    "precision": round(float(metrics.box.mp), 4),
    "recall": round(float(metrics.box.mr), 4),
    "macro_AP50": round(float(df_cls["AP50"].mean()), 4),
}

with open(out_dir / f"{args.split}_baseline_metrics.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("\n=== Baseline Results ===")
for k, v in summary.items():
    print(f"  {k}: {v}")
print("\nPer-class AP:")
print(df_cls.to_string(index=False))

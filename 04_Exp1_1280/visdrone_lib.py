"""Shared helper functions for VisDrone2019-DET notebooks (project equivalent of cv_lib.py)."""

import json
from pathlib import Path
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import yaml

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_names(data_dir):
    """Return the {class_id: class_name} dict from visdrone.yaml."""
    with open(Path(data_dir) / "visdrone.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)["names"]


def prepare_yaml(data_dir):
    """Write visdrone_run.yaml with an absolute path so Ultralytics resolves splits from any CWD."""
    data_dir = Path(data_dir).resolve()
    with open(data_dir / "visdrone.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["path"] = str(data_dir)
    out_yaml = data_dir / "visdrone_run.yaml"
    with open(out_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return out_yaml


def save_info(out_path, name, metrics, names, extra=None):
    """Save a standardized info_<name>.json summary (matching the class E2-E7 convention)."""
    rows = []
    for i, cid in enumerate(sorted(names)):
        rows.append({
            "class_id": cid,
            "class_name": names[cid],
            "AP50": round(float(metrics.box.ap50[i]), 4),
            "AP50_95": round(float(metrics.box.ap[i]), 4),
        })
    df_cls = pd.DataFrame(rows)

    info = {
        "name": name,
        "mAP50_95": round(float(metrics.box.map), 4),
        "mAP50": round(float(metrics.box.map50), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "macro_AP50": round(float(df_cls["AP50"].mean()), 4),
        "per_class": rows,
    }
    if extra:
        info.update(extra)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    return info, df_cls


def plot_training_curves(results_csv, out_dir):
    """Split Ultralytics results.csv into 3 clean figures: losses, PR, and mAP."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(results_csv)
    df.columns = df.columns.str.strip()

    # 1. Train vs Val losses
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=150)
    for ax, loss_name in zip(axes, ["box_loss", "cls_loss", "dfl_loss"]):
        ax.plot(df["epoch"], df[f"train/{loss_name}"], label="Train", linewidth=2)
        ax.plot(df["epoch"], df[f"val/{loss_name}"], label="Val", linewidth=2)
        ax.set_title(loss_name.replace("_", " ").title())
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "results_losses.png")
    plt.close(fig)

    best_epoch = int(df.loc[df["metrics/mAP50-95(B)"].idxmax(), "epoch"])

    # 2. Precision & Recall
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    for ax, (col, title) in zip(axes, [("metrics/precision(B)", "Precision"), ("metrics/recall(B)", "Recall")]):
        ax.plot(df["epoch"], df[col], marker="o", markersize=3, linewidth=2)
        ax.axvline(best_epoch, color="red", linestyle="--", alpha=0.6, label=f"Best epoch ({best_epoch})")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "results_pr.png")
    plt.close(fig)

    # 3. mAP@0.5 & mAP@0.5:0.95
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    for ax, (col, title) in zip(axes, [("metrics/mAP50(B)", "mAP@0.5"), ("metrics/mAP50-95(B)", "mAP@0.5:0.95")]):
        ax.plot(df["epoch"], df[col], marker="o", markersize=3, linewidth=2)
        ax.axvline(best_epoch, color="red", linestyle="--", alpha=0.6, label=f"Best epoch ({best_epoch})")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "results_map.png")
    plt.close(fig)


def plot_labels_summary(data_dir, out_dir):
    """Plot class instance counts (left) and box size buckets Small/Medium/Large (right)."""
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = load_names(data_dir)

    cls_counts = {cid: 0 for cid in sorted(names)}
    size_counts = {"Small (<32x32)": 0, "Medium (32-96)": 0, "Large (>96x96)": 0}
    for lbl_path in (data_dir / "train" / "labels").glob("*.txt"):
        img_path = data_dir / "train" / "images" / f"{lbl_path.stem}.jpg"
        if not img_path.exists():
            continue
        w, h = Image.open(img_path).size
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if not parts:
                continue
            cid = int(parts[0])
            area = (float(parts[3]) * w) * (float(parts[4]) * h)
            cls_counts[cid] += 1
            if area < 32**2:
                size_counts["Small (<32x32)"] += 1
            elif area < 96**2:
                size_counts["Medium (32-96)"] += 1
            else:
                size_counts["Large (>96x96)"] += 1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)
    cls_labels = [names[cid] for cid in sorted(names)]
    cls_vals = [cls_counts[cid] for cid in sorted(names)]
    ax1.barh(cls_labels[::-1], cls_vals[::-1], color="steelblue")
    ax1.set_title("Train Instances per Class")
    ax1.set_xlabel("Number of boxes")
    ax1.grid(axis="x", alpha=0.3)

    sz_labels = list(size_counts.keys())
    sz_vals = list(size_counts.values())
    total = max(sum(sz_vals), 1)
    bars = ax2.bar(sz_labels, [v / total * 100 for v in sz_vals], color=["#d95f02", "#7570b3", "#1b9e77"])
    ax2.set_title("Train Box Size Distribution (%)")
    ax2.set_ylabel("Percentage of boxes (%)")
    ax2.set_ylim(0, 100)
    ax2.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, sz_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, f"{val / total * 100:.1f}%", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_dir / "dataset_labels_summary.png")
    plt.close(fig)


def _legend_handles(names):
    colors = plt.cm.tab10(np.linspace(0, 1, len(names)))
    handles = [
        patches.Patch(edgecolor=colors[cid], facecolor="none", linewidth=2, label=f"{cid}: {names[cid]}")
        for cid in sorted(names)
    ]
    return colors, handles


def plot_3x3_gt(data_dir, split, out_path):
    """Save a 3x3 grid of ground-truth boxes colored by class (no text clutter)."""
    data_dir, out_path = Path(data_dir), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    names = load_names(data_dir)
    colors, handles = _legend_handles(names)

    imgs = sorted(p for p in (data_dir / split / "images").iterdir() if p.suffix.lower() in IMG_EXTS)[:9]
    fig, axes = plt.subplots(3, 3, figsize=(15, 13), dpi=150)
    for ax, img_path in zip(axes.flat, imgs):
        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        ax.imshow(img)
        lbl_path = data_dir / split / "labels" / f"{img_path.stem}.txt"
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if not parts:
                    continue
                cid = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:5])
                rect = patches.Rectangle(
                    ((xc - bw / 2) * w, (yc - bh / 2) * h), bw * w, bh * h,
                    linewidth=1.3, edgecolor=colors[cid], facecolor="none",
                )
                ax.add_patch(rect)
        ax.set_title(img_path.name, fontsize=8)
        ax.axis("off")

    fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=9, frameon=True)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path)
    plt.close(fig)


def plot_3x3_pred(model, data_dir, split, out_path, imgsz=640, conf=0.25):
    """Save a 3x3 grid of model predictions colored by class (no text clutter)."""
    data_dir, out_path = Path(data_dir), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    names = load_names(data_dir)
    colors, handles = _legend_handles(names)

    imgs = sorted(p for p in (data_dir / split / "images").iterdir() if p.suffix.lower() in IMG_EXTS)[:9]
    fig, axes = plt.subplots(3, 3, figsize=(15, 13), dpi=150)
    for ax, img_path in zip(axes.flat, imgs):
        img = Image.open(img_path).convert("RGB")
        res = model.predict(source=str(img_path), imgsz=imgsz, conf=conf, max_det=1000, verbose=False)[0]
        ax.imshow(img)
        if res.boxes is not None:
            for box, cid in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy().astype(int)):
                x1, y1, x2, y2 = box
                rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.3, edgecolor=colors[cid], facecolor="none")
                ax.add_patch(rect)
        ax.set_title(img_path.name, fontsize=8)
        ax.axis("off")

    fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=9, frameon=True)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path)
    plt.close(fig)

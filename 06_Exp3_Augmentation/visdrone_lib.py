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

    # 1. Train vs Val losses (supports both YOLO and RT-DETR loss column names)
    loss_cols = [
        c.split("/", 1)[1]
        for c in df.columns
        if c.startswith("train/") and f"val/{c.split('/', 1)[1]}" in df.columns
    ]
    fig, axes = plt.subplots(1, len(loss_cols), figsize=(5 * len(loss_cols), 4.2), dpi=150)
    if len(loss_cols) == 1:
        axes = [axes]
    for ax, loss_name in zip(axes, loss_cols):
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


def build_torchvision_model(arch, num_classes=11, imgsz=1280, max_det=1000):
    """Build a torchvision detector (fasterrcnn or fcos) configured for VisDrone."""
    import torchvision.models.detection as D
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.fcos import FCOSClassificationHead

    if arch == "fasterrcnn":
        model = D.fasterrcnn_mobilenet_v3_large_fpn(
            weights="DEFAULT", min_size=imgsz, max_size=imgsz, box_detections_per_img=max_det
        )
        in_feat = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_feat, num_classes)
        return model

    if arch == "fcos":
        model = D.fcos_resnet50_fpn(
            weights="DEFAULT", min_size=imgsz, max_size=imgsz, detections_per_img=max_det
        )
        in_ch = model.backbone.out_channels
        n_anchors = model.head.classification_head.num_anchors
        model.head.classification_head = FCOSClassificationHead(in_ch, n_anchors, num_classes)
        return model

    raise ValueError(f"Unknown torchvision arch: {arch}")


def _coco_eval_tv(model, val_loader, names, device, max_det=1000):
    """Fast Cython COCO evaluation with maxDets=1000 (returns mAP50-95, mAP50, recall, per_class, fps)."""
    import contextlib, io, time
    import torch
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images_gt, annots_gt, preds_dt = [], [], []
    ann_id = 1
    model.eval()
    t0, n_imgs = time.perf_counter(), 0

    with torch.no_grad():
        for imgs, targets, img_ids in val_loader:
            n_imgs += len(imgs)
            imgs_gpu = [im.to(device, non_blocking=True) for im in imgs]
            with torch.amp.autocast("cuda"):
                outputs = model(imgs_gpu)

            for im, tgt, out, img_id in zip(imgs, targets, outputs, img_ids):
                _, h, w = im.shape
                images_gt.append({"id": int(img_id), "width": int(w), "height": int(h)})
                for box, lbl in zip(tgt["boxes"].tolist(), tgt["labels"].tolist()):
                    x1, y1, x2, y2 = box
                    annots_gt.append({
                        "id": ann_id, "image_id": int(img_id), "category_id": int(lbl),
                        "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": 0,
                    })
                    ann_id += 1
                for box, score, lbl in zip(out["boxes"].cpu().tolist(), out["scores"].cpu().tolist(), out["labels"].cpu().tolist()):
                    x1, y1, x2, y2 = box
                    preds_dt.append({
                        "image_id": int(img_id), "category_id": int(lbl),
                        "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(score),
                    })

    elapsed = time.perf_counter() - t0
    fps = round(n_imgs / max(elapsed, 1e-6), 2)
    if not preds_dt:
        return 0.0, 0.0, 0.0, [], fps

    coco_gt = COCO()
    coco_gt.dataset = {
        "images": images_gt,
        "annotations": annots_gt,
        "categories": [{"id": cid + 1, "name": names[cid]} for cid in sorted(names)],
    }
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(preds_dt)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.maxDets = [10, 100, max_det]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()

    # Compute mAP50-95, mAP50, and Recall directly at maxDets[2] (= max_det)
    prec = ev.eval["precision"]  # shape: (T=10, R=101, K, A=4, M=3)
    rec = ev.eval["recall"]      # shape: (T=10, K, A=4, M=3)
    p_all = prec[:, :, :, 0, 2]
    p_50 = prec[0, :, :, 0, 2]
    r_all = rec[:, :, 0, 2]
    mAP50_95 = float(np.mean(p_all[p_all > -1])) if np.any(p_all > -1) else 0.0
    mAP50 = float(np.mean(p_50[p_50 > -1])) if np.any(p_50 > -1) else 0.0
    recall = float(np.mean(r_all[r_all > -1])) if np.any(r_all > -1) else 0.0

    # Per-class AP50 and AP50-95
    per_cls = []
    for idx, cid in enumerate(sorted(names)):
        p50 = prec[0, :, idx, 0, 2]
        pall = prec[:, :, idx, 0, 2]
        ap50 = float(np.mean(p50[p50 > -1])) if np.any(p50 > -1) else 0.0
        ap = float(np.mean(pall[pall > -1])) if np.any(pall > -1) else 0.0
        per_cls.append({"class_id": cid, "class_name": names[cid], "AP50": round(ap50, 4), "AP50_95": round(ap, 4)})

    return round(mAP50_95, 4), round(mAP50, 4), round(recall, 4), per_cls, fps


def train_and_eval_torchvision(arch, data_dir, run_dir, out_dir, imgsz=1280, epochs=15, batch=8, patience=4, seed=42):
    """Train (with resume check) and evaluate a torchvision detector, saving info_<arch>.json."""
    import torch
    from torch.utils.data import DataLoader, Dataset
    from torchvision.transforms.functional import to_tensor
    from tqdm.auto import tqdm

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir, run_dir, out_dir = Path(data_dir), Path(run_dir), Path(out_dir)
    ckpt = run_dir / "weights" / "best.pt"
    info_path = out_dir / f"info_exp2_{arch}_1280.json"
    names = load_names(data_dir)

    class VisDroneTV(Dataset):
        def __init__(self, split):
            self.imgs = sorted(p for p in (data_dir / split / "images").iterdir() if p.suffix.lower() in IMG_EXTS)
            self.lbl_dir = data_dir / split / "labels"

        def __len__(self):
            return len(self.imgs)

        def __getitem__(self, idx):
            img_path = self.imgs[idx]
            img = Image.open(img_path).convert("RGB")
            w, h = img.size
            boxes, labels = [], []
            lbl_path = self.lbl_dir / f"{img_path.stem}.txt"
            if lbl_path.exists():
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if not parts:
                        continue
                    cid = int(parts[0]) + 1  # torchvision reserves 0 for background
                    xc, yc, bw, bh = map(float, parts[1:5])
                    x1, y1 = max(0.0, (xc - bw / 2) * w), max(0.0, (yc - bh / 2) * h)
                    x2, y2 = min(float(w), (xc + bw / 2) * w), min(float(h), (yc + bh / 2) * h)
                    if x2 > x1 + 1 and y2 > y1 + 1:
                        boxes.append([x1, y1, x2, y2])
                        labels.append(cid)
            target = {
                "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                "labels": torch.tensor(labels, dtype=torch.int64),
            }
            return to_tensor(img), target, idx

    def collate_fn(batch_items):
        return tuple(zip(*batch_items))

    val_ds = VisDroneTV("val")
    val_loader = DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_fn)
    model = build_torchvision_model(arch, num_classes=len(names) + 1, imgsz=imgsz, max_det=1000).to(device)

    if ckpt.exists():
        print("Checkpoint found, skipping training:", ckpt)
        model.load_state_dict(torch.load(ckpt, map_location=device))
    else:
        train_ds = VisDroneTV("train")
        train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=2, pin_memory=True, collate_fn=collate_fn)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda")
        ckpt.parent.mkdir(parents=True, exist_ok=True)

        best_map, no_improve = float("-inf"), 0
        history = []
        for epoch in range(1, epochs + 1):
            model.train()
            tr_loss = 0.0
            for imgs, targets, _ in tqdm(train_loader, desc=f"[{arch}] Epoch {epoch}/{epochs}", leave=False):
                imgs = [im.to(device, non_blocking=True) for im in imgs]
                targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]
                optimizer.zero_grad()
                with torch.amp.autocast("cuda"):
                    loss_dict = model(imgs, targets)
                    loss = sum(loss_dict.values())
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                tr_loss += float(loss.item())

            val_map, val_map50, _, _, _ = _coco_eval_tv(model, val_loader, names, device, max_det=1000)
            print(f"[{arch}] Epoch {epoch}/{epochs} | train_loss={tr_loss/len(train_loader):.4f} | mAP50={val_map50:.4f} | mAP50-95={val_map:.4f}")
            history.append({"epoch": epoch, "train_loss": tr_loss / len(train_loader), "mAP50": val_map50, "mAP50_95": val_map})

            if val_map > best_map:
                best_map = val_map
                no_improve = 0
                torch.save(model.state_dict(), ckpt)
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"[{arch}] Early stopping at epoch {epoch}")
                    break

        pd.DataFrame(history).to_csv(run_dir / "results.csv", index=False)
        model.load_state_dict(torch.load(ckpt, map_location=device))

    if not info_path.exists():
        val_map, val_map50, recall, per_cls, fps = _coco_eval_tv(model, val_loader, names, device, max_det=1000)
        df_cls = pd.DataFrame(per_cls)
        df_cls.to_csv(out_dir / f"{arch}_per_class_metrics.csv", index=False)

        info = {
            "name": f"exp2_{arch}_1280",
            "mAP50_95": val_map,
            "mAP50": val_map50,
            "precision": None,
            "recall": recall,
            "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
            "fps": fps,
            "per_class": per_cls,
        }
        with open(info_path, "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)

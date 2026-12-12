"""Split VisDrone2019-DET into data/ready/{train, val, test} grouped by sequence ID."""

from pathlib import Path
import random
import shutil
import yaml

# Paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
ORIGINAL_DIR = PROJECT_DIR / "data" / "original"
READY_DIR = PROJECT_DIR / "data" / "ready"

# Split ratios (70% train, 15% val, 15% test)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
SEED = 42

# 1. Group all (image, label) pairs by the sequence ID (first number before '_')
groups = {}
for split_name in ["VisDrone2019-DET-train", "VisDrone2019-DET-val"]:
    img_dir = ORIGINAL_DIR / split_name / "images"
    lbl_dir = ORIGINAL_DIR / split_name / "labels"

    for img_path in sorted(img_dir.iterdir()):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        seq_id = img_path.stem.split("_")[0]
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        groups.setdefault(seq_id, []).append((img_path, lbl_path))

# 2. Shuffle sequence IDs and assign largest groups first to hit exact 70% / 15% / 15% image counts
seq_ids = sorted(groups.keys())
random.seed(SEED)
random.shuffle(seq_ids)

total_imgs = sum(len(v) for v in groups.values())
targets = {"train": total_imgs * TRAIN_RATIO, "val": total_imgs * VAL_RATIO, "test": total_imgs * (1 - TRAIN_RATIO - VAL_RATIO)}
splits = {"train": [], "val": [], "test": []}
split_sizes = {"train": 0, "val": 0, "test": 0}

for seq_id in sorted(seq_ids, key=lambda s: len(groups[s]), reverse=True):
    best = max(splits, key=lambda k: (targets[k] - split_sizes[k]) / targets[k])
    splits[best].append(seq_id)
    split_sizes[best] += len(groups[seq_id])

# 3. Clear previous train/val/test inside data/ready/ and copy files
for sub in ["train", "val", "test"]:
    if (READY_DIR / sub).exists():
        shutil.rmtree(READY_DIR / sub, ignore_errors=True)
(READY_DIR / "visdrone.yaml").unlink(missing_ok=True)

counts = {}
for split_name, split_seqs in splits.items():
    out_img_dir = READY_DIR / split_name / "images"
    out_lbl_dir = READY_DIR / split_name / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    n_imgs = 0
    for seq_id in split_seqs:
        for img_path, lbl_path in groups[seq_id]:
            shutil.copy2(img_path, out_img_dir / img_path.name)
            if lbl_path.exists():
                shutil.copy2(lbl_path, out_lbl_dir / lbl_path.name)
            n_imgs += 1

    counts[split_name] = n_imgs

# 4. Write data/ready/visdrone.yaml
with open(ORIGINAL_DIR / "visdrone.yaml", "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

ready_cfg = {
    "path": ".",
    "train": "train/images",
    "val": "val/images",
    "test": "test/images",
    "nc": cfg["nc"],
    "names": cfg["names"],
}
with open(READY_DIR / "visdrone.yaml", "w", encoding="utf-8") as f:
    yaml.safe_dump(ready_cfg, f, sort_keys=False)

# 5. Summary
total = sum(counts.values())
print("\nStats in data/ready/:")
for split_name, n_imgs in counts.items():
    print(f"  {split_name:<5}: {n_imgs} images ({n_imgs / total * 100:.1f}%)")
print(f"  Total: {total} fotos")

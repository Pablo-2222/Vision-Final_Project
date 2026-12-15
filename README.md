# Vision-Final_Project — Drone Object Detection (VisDrone2019-DET)

Final project for **Computer Vision** (University Master's Degree in Machine Learning · UPNA · 2026/27).

---

## 1. Problem Statement
The goal is to detect and classify vehicles and pedestrians in aerial imagery captured from drones (**VisDrone2019-DET**). Compared to standard ground-level object detection, drone imagery introduces specific challenges: tiny objects, high instance density per frame, heavy occlusions, and strong class imbalance.

---

## 2. Dataset & EDA Findings
The dataset is formatted in YOLO format (`class x_center y_center w h`, normalized) with **10 classes**: `pedestrian`, `people`, `bicycle`, `car`, `van`, `truck`, `tricycle`, `awning-tricycle`, `bus`, and `motor`.

| Original Split | Images | Total Boxes | Avg Boxes / Img | Median Resolution |
| :--- | :---: | :---: | :---: | :---: |
| `VisDrone2019-DET-train` | 6,471 | 343,205 | 53.04 (max 902) | 1400 × 1050 |
| `VisDrone2019-DET-val` | 548 | 38,759 | 70.73 (max 317) | 1360 × 765 |

**Key findings from [01_EDA/eda.ipynb](01_EDA/eda.ipynb):**
1. **Tiny objects:** **48.3%** of cars are small (`< 32×32 px`, median area `1100 px²`) and pedestrians average `15.9 × 30.7 px`. Downscaling directly to `640×640` severely degrades these instances.
2. **High object density:** Dozens of objects per frame (up to 902 in a single image).
3. **Class imbalance:** `car` (41.61%) and `pedestrian` (23.09%) dominate, while minority classes (`bus`, `awning-tricycle`, `tricycle`, `bicycle`) represent a small fraction of annotations.
4. **Sequence grouping (Data Leakage):** Images belong to video sequences (identified by the `<seq_id>_...` filename prefix) and are **not i.i.d.** Splitting `train`, `val`, and `test` must be done **by sequence group** to avoid leakage between consecutive frames.

---

## 3. Success Metrics
All modeling decisions are evaluated against the baseline on `data/ready/val` (reserving `data/ready/test` strictly for final evaluation).

### Foundational Concepts
* **Intersection over Union (IoU):** Measures the spatial overlap between a predicted bounding box $B_p$ and a ground-truth bounding box $B_{gt}$:

  $$\text{IoU}(B_p, B_{gt}) = \frac{\text{Area}(B_p \cap B_{gt})}{\text{Area}(B_p \cup B_{gt})}$$

  A prediction is counted as a **True Positive (TP)** if $\text{IoU} \ge t$ (for a threshold $t$) and the predicted class is correct; otherwise it is a **False Positive (FP)**. Unmatched ground-truth objects are **False Negatives (FN)**.

* **Precision ($P$) and Recall ($R$):**

  $$P = \frac{TP}{TP + FP}, \qquad R = \frac{TP}{TP + FN}$$

  *Precision* answers "of all predicted boxes, how many are right?", while *Recall* answers "of all real objects in the scene, how many did the detector find?" (critical in dense VisDrone frames).

* **Average Precision ($\text{AP}_c$):** For class $c$, predictions are ranked by confidence score to trace the Precision–Recall curve $P_c(r)$. $\text{AP}_c$ is the area under this curve (interpolated over 101 recall points in COCO):

  $$\text{AP}_c = \int_0^1 P_{\text{interp}, c}(r)\,dr \approx \frac{1}{101} \sum_{r \in \{0, 0.01, \dots, 1\}} \max_{\tilde{r} \ge r} P_c(\tilde{r})$$

### Project Evaluation Metrics

1. **Primary Metrics (Overall Detection Accuracy):**
   * **Mean Average Precision at IoU 0.50 (`mAP@0.5`):** Average $\text{AP}_c$ across all $C = 10$ classes using a single overlap threshold $t = 0.50$:

     $$\text{mAP@0.5} = \frac{1}{C} \sum_{c=1}^{C} \text{AP}_c(\text{IoU} \ge 0.50)$$

   * **COCO Mean Average Precision (`mAP@0.5:0.95`):** Primary strict metric averaging $\text{mAP}$ across 10 IoU thresholds from $0.50$ to $0.95$ in steps of $0.05$ ($T = \{0.50, 0.55, \dots, 0.95\}$):

     $$\text{mAP@0.5:0.95} = \frac{1}{|T|} \sum_{t \in T} \frac{1}{C} \sum_{c=1}^{C} \text{AP}_c(\text{IoU} \ge t)$$

     Rewarding tight localization is especially important when objects are only a few pixels wide.

2. **Diagnostic Metrics (Aligned with EDA Challenges):**
   * **Per-Class `AP@0.5` and Macro-Averaged `AP@0.5` (`macro_AP50`):** Evaluates each of the 10 classes individually so majority classes (`car`, `pedestrian`) do not mask poor performance on rare classes (`bus`, `tricycle`, `awning-tricycle`).
   * **Small-Object Average Precision (`AP_small`):** $\text{AP}$ computed exclusively over ground-truth boxes with pixel area $< 32 \times 32\text{ px}$ ($\text{Area} < 1024\text{ px}^2$), directly measuring progress on the dataset's main bottleneck.

3. **Operational Metrics (Explored in Later Experiments):**
   * **Inference Latency & Throughput (`FPS`):** Average forward-pass time per image ($\text{ms/img}$) and frames per second ($\text{FPS} = 1000 / \text{latency}_{\text{ms}}$).
   * **Model Complexity:** Total trainable parameters and FLOPs, measuring the accuracy–efficiency trade-off for on-board drone deployment.

---

## 4. Roadmap & Project Status
- [x] **Step 1 — EDA:** Resolution, object density, class imbalance, and bounding-box scale analysis in [01_EDA/eda.ipynb](01_EDA/eda.ipynb).
- [x] **Step 2 — Sequence-Grouped Split (`data/ready/`):** [02_Data_Preparation/prepare_dataset.py](02_Data_Preparation/prepare_dataset.py) pools all 7,019 labeled images and splits by sequence ID (`<seq_id>_...`) into `train` (**4,913** images, **70.0%**), `val` (**1,053** images, **15.0%**), and `test` (**1,053** images, **15.0%**) with **0 sequence overlap**, generating `data/ready/visdrone.yaml`.
- [x] **Step 3 — Baseline (`03_Baseline/`):** Fine-tuned `YOLO11n` at `640×640` with standard preprocessing (`[0, 1]` normalization and resize, `max_det=1000`) on `data/ready/train` (early stopped at epoch 19, best checkpoint at epoch 9) and evaluated on `data/ready/val` ([03_Baseline.ipynb](03_Baseline/03_Baseline.ipynb)).

### Baseline Results (`YOLO11n @ 640×640`, `data/ready/val`)

| Metric | Value |
| :--- | :---: |
| **`mAP@0.5:0.95`** | **0.1057** |
| **`mAP@0.5`** | **0.1944** |
| **`Precision`** | **0.3134** |
| **`Recall`** | **0.2357** |
| **`macro_AP50`** | **0.1944** |

<details>
<summary>Per-class AP breakdown on <code>data/ready/val</code></summary>

| Class | `AP@0.5` | `AP@0.5:0.95` |
| :--- | :---: | :---: |
| `car` | 0.5270 | 0.3191 |
| `bus` | 0.2643 | 0.1719 |
| `van` | 0.2399 | 0.1522 |
| `pedestrian` | 0.2329 | 0.0928 |
| `truck` | 0.2040 | 0.1205 |
| `motor` | 0.1596 | 0.0594 |
| `people` | 0.0994 | 0.0326 |
| `tricycle` | 0.0950 | 0.0479 |
| `awning-tricycle` | 0.0770 | 0.0428 |
| `bicycle` | 0.0447 | 0.0182 |

</details>

**Key Baseline Diagnostics:**
1. **Severe missed detections on tiny objects (low Recall = `0.2357`):** In the normalized confusion matrix, **56%** of `people`, **51%** of `pedestrian`, **49%** of `bicycle`, and **40%** of `motor` are missed as `background` at `640×640`.
2. **Early overfitting:** Training stopped at epoch 19 (best epoch 9) as validation losses plateaued and started rising while training losses kept dropping.
3. **Fine-grained class confusion:** `van` → `car` (46%), `truck` → `car` (30%), `bus` → `car` (26%) / `truck` (19%), and `people` → `pedestrian` (23%).

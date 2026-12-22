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


- [x] **Step 4 — Experiment 1 (`04_Exp1_1280/`):** Kept `YOLO11n` and identical preprocessing, changing only input resolution from `640×640` to `1280×1280` (early stopped at epoch 18, best checkpoint at epoch 8) ([04_Exp1_1280.ipynb](04_Exp1_1280/04_Exp1_1280.ipynb)).

### Experiment 1 Comparison (`YOLO11n @ 1280×1280` vs Baseline `640×640`, `data/ready/val`)

| Metric | Baseline (`640`) | Exp 1 (`1280`) | Delta |
| :--- | :---: | :---: | :---: |
| **`mAP@0.5:0.95`** | 0.1057 | **0.1984** | **+0.0927** (+87.7%) |
| **`mAP@0.5`** | 0.1944 | **0.3404** | **+0.1460** (+75.1%) |
| **`Precision`** | 0.3134 | **0.4459** | **+0.1325** |
| **`Recall`** | 0.2357 | **0.3604** | **+0.1247** |
| **`macro_AP50`** | 0.1944 | **0.3404** | **+0.1460** |

**Key Exp 1 Takeaways:**
1. **Tiny-object detection nearly doubled–quadrupled:** `pedestrian` `AP@0.5` rose `0.2329 → 0.4563`, `people` `0.0994 → 0.2385`, `motor` `0.1596 → 0.3445`, and `bicycle` `0.0447 → 0.1734`. Missed-as-background rates dropped by roughly half across all small classes.
2. **Remaining bottlenecks:** Validation losses still plateau early around epoch 8 (overfitting), and fine-grained class confusion persists (`van` → `car` 42%, `tricycle` → `motor` 24%, `people` → `pedestrian` 24%, `bus` → `truck` 21%).

- [x] **Step 5 — Experiment 2 (`05_Exp2_Models/`):** Compared four distinct detector families at `1280×1280` (`YOLO11m`, `RT-DETR-L`, `FCOS ResNet50-FPN`, and `Faster R-CNN MobileNetV3-FPN`) alongside `YOLO11n @ 1280` ([05_Exp2_Models.ipynb](05_Exp2_Models/05_Exp2_Models.ipynb)).

### Experiment 2 Comparison (`1280×1280`, `data/ready/val`)

| Model | Family | `mAP@0.5:0.95` | `mAP@0.5` | `Recall` | Params (M) | FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`RT-DETR-L`** | Transformer (DETR) | **0.3058** | **0.4937** | **0.5062** | 32.83 | 61.08 |
| `YOLO11m` | One-stage CNN | 0.2681 | 0.4431 | 0.4491 | 20.06 | **149.35** |
| `YOLO11n` *(Exp 1)* | One-stage CNN | 0.1984 | 0.3404 | 0.3604 | — | — |
| `FCOS (ResNet50-FPN)` | Anchor-free CNN | 0.1835 | 0.3176 | 0.3692 | 32.09 | 15.70 |
| `Faster R-CNN (MobileNetV3)` | Two-stage R-CNN | 0.0873 | 0.1814 | 0.1745 | 18.98 | 34.54 |

**Key Exp 2 Takeaways:**
1. **`RT-DETR-L` is the clear accuracy winner:** It outperforms `YOLO11m` across **every single class** (`mAP@0.5:0.95` **0.3058** vs 0.2681; `mAP@0.5` **0.4937** vs 0.4431; `Recall` **0.5062** vs 0.4491) while still running at **61.08 FPS** without NMS.
2. **Speed–accuracy trade-off:** `YOLO11m` is 2.4× faster (**149.35 FPS**) with smaller parameter count (20.06M), making it a strong lightweight reference for deployment/optimization later.

- [x] **Step 6 — Experiment 3 (`06_Exp3_Augmentation/`):** Added domain-preserving Data Augmentation (`fliplr=0.5`, `scale=0.3`, `translate=0.1`, `hsv_h=0.015`, `hsv_s=0.4`, `hsv_v=0.4`, `mosaic=0.5`, `close_mosaic=10`, without `flipud`/`mixup`/`erasing`) to `RT-DETR-L @ 1280×1280` (early stopped at epoch 17, best checkpoint at epoch 9) ([06_Exp3_Augmentation.ipynb](06_Exp3_Augmentation/06_Exp3_Augmentation.ipynb)).

### Experiment 3 Comparison (`RT-DETR-L @ 1280`: No Aug vs Domain-Preserving Aug, `data/ready/val`)

| Metric | Exp 2 (No Aug) | Exp 3 (With Aug) | Delta |
| :--- | :---: | :---: | :---: |
| **`mAP@0.5:0.95`** | 0.3058 | **0.3282** | **+0.0224** (+7.3%) |
| **`mAP@0.5`** | 0.4937 | **0.5266** | **+0.0329** (+6.7%) |
| **`Precision`** | — | **0.5957** | — |
| **`Recall`** | 0.5062 | **0.5225** | **+0.0163** |

**Key Exp 3 Takeaways:**
1. **Overfitting dramatically reduced:** `Giou Loss` and `L1 Loss` train/val curves now nearly overlap through epoch 17, pushing the best checkpoint from epoch 6 to epoch 9.
2. **All 10 classes improved:** Notably `tricycle` (`0.3163 → 0.3687`, +0.0524), `motor` (`0.5014 → 0.5483`, +0.0469), `van` (`0.5667 → 0.6106`, +0.0439), `bus` (`0.6245 → 0.6656`, +0.0411), and `awning-tricycle` (`0.2073 → 0.2482`, +0.0409).
3. **Remaining gap:** `awning-tricycle` (`0.2482`), `tricycle` (`0.3687`), `bicycle` (`0.3865`), and `people` (`0.4032`) still trail majority classes (`car` `0.8367`), pointing directly to class-imbalance / small-object handling or optimization next.

- [x] **Step 7 — Experiment 4 (`07_Exp4_Imbalance/`):** Applied controlled image-level oversampling on `train` only (`awning-tricycle` 3×, `tricycle`/`bicycle` 2×; `4,913 → 8,710` images) with the same `RT-DETR-L @ 1280×1280` + augmentation setup (early stopped at epoch 23, best checkpoint at epoch 15) ([07_Exp4_Imbalance.ipynb](07_Exp4_Imbalance/07_Exp4_Imbalance.ipynb)).

### Experiment 4 Comparison (`RT-DETR-L @ 1280 + Aug`: Original vs Oversampled `train`, `data/ready/val`)

| Metric | Exp 3 (Aug) | Exp 4 (Aug + Oversampling) | Delta |
| :--- | :---: | :---: | :---: |
| **`mAP@0.5:0.95`** | 0.3282 | **0.3320** | **+0.0038** |
| **`mAP@0.5`** | 0.5266 | **0.5348** | **+0.0082** |
| **`Precision`** | 0.5957 | **0.6032** | **+0.0075** |
| **`Recall`** | 0.5225 | **0.5346** | **+0.0121** |
| **`macro_AP50`** | 0.5266 | **0.5348** | **+0.0082** |

**Key Exp 4 Takeaways:**
1. **New best overall score:** Reached **`mAP@0.5:0.95 = 0.3320`**, **`mAP@0.5 = 0.5348`**, and **`Recall = 0.5346`** (over **3.1×** the initial baseline `mAP@0.5:0.95` of `0.1057`).
2. **Mixed effect on rare classes (key paper insight):** `tricycle` (`+0.0277`), `people` (`+0.0272`), `motor` (`+0.0266`), `bus` (`+0.0230`), and `pedestrian` (`+0.0196`) improved, while **`awning-tricycle` dropped (`0.2482 → 0.2224`, -0.0258)** and `van` dropped (`-0.0275`). As seen in `results_losses.png`, repeating the exact same rare-class images 3× drove `Train Cls Loss` down to `0.413` while `Val Cls Loss` climbed to `0.531` (memorization of those repeated frames).

- [x] **Step 8 — Experiment 5 (`08_Exp5_MergePerson/`):** Merged `pedestrian` + `people` → `person` (9 classes total) on the clean Exp 3 base (`RT-DETR-L @ 1280×1280 + Aug`, no oversampling; early stopped at epoch 28, best checkpoint at epoch 20) ([08_Exp5_MergePerson.ipynb](08_Exp5_MergePerson/08_Exp5_MergePerson.ipynb)).

### Experiment 5 Results (`RT-DETR-L @ 1280 + Aug`, 9 classes vs Exp 3 10 classes, `data/ready/val`)

| Metric | Exp 3 (10 classes) | Exp 5 (9 classes) | Delta |
| :--- | :---: | :---: | :---: |
| **`mAP@0.5:0.95`** | 0.3282 | **0.3534** | **+0.0252** |
| **`mAP@0.5`** | 0.5266 | **0.5584** | **+0.0318** |
| **`Precision`** | 0.5957 | **0.6245** | **+0.0288** |
| **`Recall`** | 0.5225 | **0.5440** | **+0.0215** |
| **`macro_AP50`** | 0.5266 | **0.5585** | **+0.0319** |

**Key Exp 5 Takeaways:**
1. **`person` beats both original classes:** `person` achieved **`AP@0.5 = 0.6747`** (vs `pedestrian` `0.6281` and `people` `0.4032` in Exp 3).
2. **Genuine gains even on unchanged classes:** Because removing the ambiguous `pedestrian` vs `people` label conflict allowed cleaner convergence up to epoch 20 (vs epoch 9 in Exp 3), unchanged classes also improved markedly: `truck` (**+0.0374**), `tricycle` (**+0.0374**), `bicycle` (**+0.0294**), and `motor` (**+0.0289**).
3. *Taxonomy note:* Overall `mAP` spans 9 classes instead of 10, so per-class metrics on the 8 unchanged classes are reported alongside overall `mAP` for scientific fairness.

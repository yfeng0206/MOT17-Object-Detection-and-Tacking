# YOLOv8 + MOT17Det — Sanity Check & Baseline Single-Frame Eval

This repo contains two notebooks to help you quickly verify:

1) **YOLOv8 runs correctly** on your machine (**sanity check**)  
2) **Your MOT17Det ground-truth parsing + prediction-vs-truth matching is correct** (**baseline single-frame eval**)

It’s meant to answer:
- “Can I run YOLOv8 inference end-to-end?”
- “Am I reading `gt.txt` correctly?”
- “Are boxes aligned, and do my HIT / FP / MISS stats make sense?”

---

## Notebooks

### 1) `Yolo Sanity Check.ipynb`
**Purpose:** Fast “does it run?” check.

Typical actions:
- Load `YOLO("yolov8n.pt")` (or `yolov8s.pt`)
- Run inference on a single image
- Render results (or inspect returned boxes)

Run this first if:
- Ultralytics install is new
- You’re unsure about CUDA / MPS / CPU setup
- You want to confirm the model can execute before evaluating anything

---

### 2) `Yolo Baseline Single.ipynb`
**Purpose:** Evaluate **one frame** with GT to confirm your pipeline:

- Load one frame (e.g., `MOT17-13/img1/000008.jpg`)
- Parse GT boxes from `gt/gt.txt`
- Run YOLO predictions
- Match predictions ↔ GT using a chosen overlap rule
- Print **HITS / FALSE POSITIVES / MISSES**
- Draw an annotated plot showing which boxes are hits/misses/FPs with IDs

---

## Dataset Layout Assumption (MOT17Det)

Example sequence:
```
MOT17Det/
  train/
    MOT17-13/
      img1/
        000001.jpg
        000002.jpg
        ...
      gt/
        gt.txt
```

Ground-truth format in `gt/gt.txt` is treated as:
```
frame, id, left, top, width, height, confFlag, class, visibility
```

For pedestrian detection, typical filtering is:
- `confFlag == 1`
- `class == 1` (pedestrian)

---

## Matching Rules: IoU vs “Overlap Coverage”

### Why “close enough” boxes can still be counted as MISS
The baseline notebook can use **IoU thresholding** to define a HIT:

> HIT if `IoU(pred, gt) >= threshold`

**IoU = intersection_area / union_area**

If the predicted box is slightly larger or shifted, the union area grows and IoU can drop—even if visually the boxes look close. This can cause:
- a prediction to be labeled **FP**
- the GT box to be labeled **MISS**
…when your eyes say “that’s basically correct.”

### Choosing the threshold
- **Higher threshold (e.g., IoU ≥ 0.70):** stricter, more misses if boxes aren’t tight  
- **Lower threshold (e.g., IoU ≥ 0.65):** more forgiving, fewer misses for “close enough” boxes  

In the examples below, `0.70` was too strict for two predictions that visually look correct, so the threshold was lowered to `0.65` to treat them as hits.

> Note: In this repo, “matching threshold” refers to the **IoU/overlap threshold** used for HIT/FP/MISS matching (not the model confidence score that filters predictions).

---

## Example Result Images

Put your generated comparison images under a repo folder (recommended):
```
results/
  baseline_single/
    iou_0.70_full.png
    iou_0.70_zoom.png
    iou_0.65_full.png
    iou_0.65_zoom.png
```

Then you can embed them in GitHub like this (replace paths as you prefer):

### IoU = 0.70 (full frame)
![IoU 0.70 Full](Results/baseline_single/iou_0.70_full.png)

### IoU = 0.70 (zoomed)
![IoU 0.70 Zoom](Results/results/baseline_single/iou_0.70_zoom.png)

### IoU = 0.65 (full frame)
![IoU 0.65 Full](Results/results/baseline_single/iou_0.65_full.png)

### IoU = 0.65 (zoomed)
![IoU 0.65 Zoom](Results/results/baseline_single/iou_0.65_zoom.png)

**Tip:** If you keep images inside the repo, you can usually set `INSERT_PATH_HERE` to empty and use relative paths like:
`results/baseline_single/iou_0.70_full.png`

---

## How to Run

### Step 1 — Sanity check
Open and run:
- `Yolo Sanity Check.ipynb`

Confirm:
- the model loads
- inference runs on a sample image
- you can see results or extracted boxes

### Step 2 — Baseline single-frame eval
Open and run:
- `Yolo Baseline Single.ipynb`

You can change:
- model weights (`yolov8n.pt`, `yolov8s.pt`, or your fine-tuned weights)
- model confidence threshold used to filter predictions (e.g., `conf_thres = 0.4`)
- matching threshold (IoU=0.70 vs 0.65)

The notebook prints:
- `HITS`
- `FALSE POSITIVES`
- `MISSES`

…and overlays IDs:
- GT boxes labeled like `G<ID>`
- predicted boxes labeled like `P<index>`
- matches like `G<ID><->P<index>`

---

## Notes / Tips

- If you see lots of misses on small far-away pedestrians, try:
  - lower model confidence threshold (e.g., `conf_thres = 0.15`)
  - increase inference resolution (e.g., `imgsz=960` or `1280`)

- Always verify visually first.
  If boxes are obviously misaligned, your parsing (frame indexing, coordinate conversion) is wrong.

---

## What This Repo Does NOT Do (Yet)
- full mAP computation
- MOTChallenge test submission format
- tracking evaluation (MOTA/IDF1)

This is intentionally a “first milestone” to validate the pipeline and baseline behavior.

# Label Studio Integration Guide — Road Marking Intelligence (RMI)

A step‑by‑step, **downloadable** guide to wire **Label Studio** into your local, open‑source RMI pipeline so you can: annotate road markings → export labels → train models → loop predictions back for faster labeling. Everything runs locally.

---

## 1) What you’ll build

- A **Label Studio project** with polygon/brush tools for road markings.
- A consistent **class schema** shared by Label Studio, SegFormer (semantic seg), and YOLOv8‑seg (arrow instances).
- **Export → convert** jobs that turn LS exports into masks/COCO your training code expects.
- **Model‑assisted labeling**: auto‑prelabel new tiles using your trained models, then correct in LS.

---

## 2) Prerequisites

- Python 3.10+
- Your RMI env (PyTorch, Ultralytics, OpenCV, GeoPandas).
- Install Label Studio locally:
  ```bash
  pip install label-studio
  label-studio start  # http://localhost:8080
  ```
- (Optional) Docker:
  ```bash
  docker run -it -p 8080:8080 --name label-studio heartexlabs/label-studio:latest
  ```

---

## 3) Folder layout (RMI + LS)

```
rmi/
├─ data/
│  ├─ raw/                    # input images (PNG/GeoTIFF)
│  ├─ tiles/                  # optional tiles for labeling/train
│  ├─ labels/
│  │  ├─ ls_exports/          # raw LS export zips/json
│  │  ├─ seg_masks/           # class-index PNG masks (for SegFormer)
│  │  └─ coco_arrows/         # COCO JSON + images (for YOLOv8-seg arrows)
│  └─ models/                 # trained weights
├─ tools/
│  ├─ ls_config.xml           # Label Studio labeling config
│  ├─ ls_export_to_masks.py   # Convert LS export → semantic masks
│  ├─ ls_export_to_coco.py    # Convert LS export → COCO instances (arrows)
│  └─ push_prelabels.py       # Send model predictions back to LS
└─ configs/
   ├─ segformer.yaml
   └─ yolo.yaml
```

---

## 4) Labeling configuration (classes & tools)

Create `tools/ls_config.xml` and paste:

```xml
<View>
  <Image name="img" value="$image" zoom="true" rotateControl="true"/>
  <!-- Brush for semantic classes -->
  <BrushLabels name="seg" toName="img">
    <Label value="lane_center_solid" background="#22c55e"/>
    <Label value="lane_center_dashed" background="#eab308"/>
    <Label value="lane_edge_solid" background="#3b82f6"/>
    <Label value="stop_bar" background="#ef4444"/>
    <Label value="crosswalk" background="#f97316"/>
    <Label value="hatched" background="#8b5cf6"/>
  </BrushLabels>

  <!-- Polygon for arrow instances (instance segmentation) -->
  <PolygonLabels name="arrow" toName="img" strokeWidth="2">
    <Label value="arrow_left" background="#06b6d4"/>
    <Label value="arrow_right" background="#ec4899"/>
    <Label value="arrow_straight" background="#ffffff" />
    <Label value="arrow_u" background="#10b981"/>
  </PolygonLabels>

  <!-- Optional attributes -->
  <Choices name="quality" toName="img" choice="single" showInline="true">
    <Choice value="ok"/><Choice value="shadow"/><Choice value="worn"/>
  </Choices>
</View>
```

**Notes**
- Use **Brush** for region/semantic classes (lines, bars, crosswalks, hatched).
- Use **Polygon** for **arrow instances** (each arrow = a separate object).
- Keep these **exact class names** across training configs.

---

## 5) Create and populate an LS project

1) Start LS → **Create Project** → paste `ls_config.xml` into **Labeling Setup** → **Save**.  
2) **Upload** images (drag‑drop or “Import” with local file paths/URLs).  
3) Start labeling with the brush & polygon tools. Use `quality` choice if needed.

---

## 6) Exporting annotations

In the project → **Export** → pick **JSON** (always available). You can also export **COCO**; however, mixed semantic+instance schemas are most reliably handled via JSON + converters. Save the export to `data/labels/ls_exports/export_YYYYMMDD.json` (or zip).

---

## 7) Convert LS export → semantic masks (SegFormer)

Create `tools/ls_export_to_masks.py`:

```python
#!/usr/bin/env python
import json, os
from pathlib import Path
import numpy as np
import cv2

# Map LS label names to class indices
CLASS2IDX = {
    "background": 0,
    "lane_center_solid": 1,
    "lane_center_dashed": 2,
    "lane_edge_solid": 3,
    "stop_bar": 4,
    "crosswalk": 5,
    "hatched": 6,
}

def poly_to_mask(img_h, img_w, points):
    pts = np.array(points, dtype=np.int32)
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 1)
    return mask

def run(ls_export_json, out_dir):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(Path(ls_export_json).read_text())

    for task in data:
        img_path = task["data"]["image"].replace("file://","").replace("localhost","")
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            print("WARN: cannot read", img_path); continue
        h, w = img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)

        for ann in task.get("annotations", []):
            for res in ann.get("result", []):
                if res["from_name"] == "seg":  # BrushLabels
                    label = res["value"]["brushlabels"][0]
                    cls = CLASS2IDX[label]
                    if "points" in res["value"]:
                        pts = [(int(x*w/100), int(y*h/100)) for x,y in res["value"]["points"]]
                        mask = np.maximum(mask, poly_to_mask(h, w, pts) * cls)
        out_mask = out_dir / (Path(img_path).stem + "_mask.png")
        cv2.imwrite(str(out_mask), mask)
        print("Wrote", out_mask)

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True, help="Label Studio JSON export")
    ap.add_argument("--out", default="data/labels/seg_masks", help="Output dir for masks")
    args = ap.parse_args()
    run(args.export, args.out)
```

---

## 8) Convert LS export → COCO instances (YOLOv8‑seg, arrows)

Create `tools/ls_export_to_coco.py` (similar structure). It parses arrow polygons and writes a valid `instances.json` for YOLO/COCO.

---

## 9) Train with the generated datasets

- **SegFormer:** train on images + class‑index masks.  
- **YOLOv8‑seg:** train on COCO instances.  

---

## 10) Model‑assisted labeling (prelabels → LS)

Use LS API to import predictions as prelabels so annotators only correct mistakes.

---

## 11) Summary

- **Label Studio’s role**: annotation UI → creates ground truth.  
- **Your scripts**: convert LS JSON to masks/COCO.  
- **Your models**: SegFormer + YOLOv8 train on those exports.  
- **Feedback loop**: push predictions back to LS → corrections → better data → retrain.

---

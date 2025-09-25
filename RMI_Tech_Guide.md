# Road Marking Intelligence (RMI) — Local, Open-Source POC

A complete, **local-only** technical guide to build a “works like a charm” proof-of-concept that:
1) ingests aerial (or LiDAR-intensity) road images,  
2) detects and understands road markings (lanes, stop bars, crosswalks, chevrons, arrows),  
3) outputs **clean vector layers** (GeoJSON) and a visual overlay for QA.

The stack is fully **open source** and runs on a single workstation (GPU recommended).

---

## 0) Key Design

- **Two-model approach** (high accuracy):
  - **Segmentation** → mark pixels for line/polygon classes (SegFormer).
  - **Instance segmentation** → detect & orient turn **arrows** (YOLOv8-seg).
- **Rule-based vectorization & topology**:
  - Raster masks → centerlines/rectangles/polygons (Shapely/GeoPandas).
  - Infer “purpose” (center vs edge, dashed vs solid, stop control, arrow intent).
- **Local QA & metrics** with Streamlit + QGIS.

---

## 1) Folder Layout

```
rmi/
├─ env.yml
├─ README.md
├─ data/
│  ├─ raw/                # your source GeoTIFF/PNG tiles
│  ├─ tiles/              # auto-generated tiles for training/inference
│  ├─ labels/             # CVAT/Label Studio exports
│  ├─ models/             # trained weights (segformer, yolo)
│  └─ outputs/
│     ├─ vectors/         # GeoJSON layers
│     ├─ overlays/        # PNG visual overlays
│     └─ masks_debug/     # optional raster masks for debugging
├─ configs/
│  ├─ segformer.yaml      # segmentation training config
│  └─ yolo.yaml           # arrow instance training config
├─ rmi/
│  ├─ io.py               # geospatial I/O, tiling
│  ├─ preprocessing.py    # normalization, augment-like transforms for inference
│  ├─ seg_infer.py        # SegFormer inference wrapper
│  ├─ arrow_infer.py      # YOLOv8-seg inference wrapper
│  ├─ postprocess.py      # per-class mask cleanup
│  ├─ vectorize.py        # skeletonization, line fit, rectangles, polygons
│  ├─ topology.py         # lane graph, purpose inference (rules)
│  ├─ styles.py           # overlay drawing rules (dashes, widths, arrows)
│  ├─ metrics.py          # vector hit-rate, continuity, heading error
│  └─ infer.py            # main pipeline entrypoint (folder → GeoJSON/overlays)
├─ training/
│  ├─ segformer_train.py  # SegFormer training loop
│  ├─ yolo_train.sh       # YOLOv8-seg training command
│  └─ dataset.py          # dataset loaders (COCO/masks)
└─ apps/
   └─ viewer.py           # Streamlit QA viewer (imagery + vectors)
```

---

## 2) Environment & Dependencies

**`env.yml`**
```yaml
name: rmi
channels: [conda-forge, pytorch, nvidia]
dependencies:
  - python=3.10
  - pytorch
  - pytorch-cuda=12.1  # omit if CPU-only
  - torchvision
  - cudatoolkit=12.1   # omit if CPU-only
  - numpy
  - scipy
  - scikit-image
  - shapely
  - geopandas
  - rtree
  - rasterio
  - pyproj
  - tqdm
  - pyyaml
  - pillow
  - pip
  - pip:
      - opencv-python-headless
      - albumentations
      - transformers
      - evaluate
      - ultralytics==8.*   # YOLOv8 (AGPLv3)
      - streamlit
      - fastjsonschema
```

Create & activate:
```bash
conda env create -f env.yml
conda activate rmi
```

---

## 3) Data Preparation

1) **Collect imagery** into `data/raw/`. Prefer GeoTIFF with CRS/transform metadata. If you have huge mosaics, tile them first (see `io.py` tiler).
2) **Class schema**  
   - Segmentation (semantic): `lane_center_dashed`, `lane_center_solid`, `lane_edge_solid`, `stop_bar`, `crosswalk`, `hatched`.
   - Arrows (instance): `arrow_left`, `arrow_right`, `arrow_straight`, `arrow_u`.
3) **Annotate** 300–600 tiles (1024×1024) in **CVAT** or **Label Studio**:
   - Lines as thin polygons (3–5 px width buffer is OK).
   - Export **COCO** for arrows (instance) and **per-class PNG masks** or **COCO panoptic/semantic** for the rest.
4) Drop exports in `data/labels/`.

---

## 4) Configs

**`configs/segformer.yaml`**
```yaml
model: segformer_b2
classes:
  - lane_center_dashed
  - lane_center_solid
  - lane_edge_solid
  - stop_bar
  - crosswalk
  - hatched
train:
  image_size: 1024
  batch_size: 8
  epochs: 80
  lr: 6e-5
  weight_decay: 0.01
  loss: ce+dice
  class_weights: [1.5,1.2,1.2,1.0,1.0,1.0]
  augmentations:
    brightness_contrast: true
    gaussian_noise: true
    motion_blur: true
    perspective: 0.04
    rotate_deg: 7
    hue_sat: 6
    shadows: true
val:
  image_size: 1024
paths:
  images: data/tiles/images
  masks: data/tiles/masks
  out_dir: data/models/segformer
```

**`configs/yolo.yaml`** (Ultralytics dataset spec)
```yaml
path: data/tiles
train: images/train
val: images/val
names:
  0: arrow_left
  1: arrow_right
  2: arrow_straight
  3: arrow_u
```

---

## 5) Core Modules (technical details)

### `rmi/io.py`
- **Purpose**: Safe geospatial I/O, tiling, and writing vectors.
- **Key functions**:
  - `read_image(path) -> (img, meta)`: returns `H×W×C` (BGR) and `{transform, crs, dtype}` if GeoTIFF, else None for geo fields.
  - `write_geojson(gdf, path)`: serializes GeoPandas to GeoJSON.
  - `tile_image(path, out_dir, size=1024, overlap=0.15)`: writes overlapping tiles with a manifest (keeps pixel→map transform per tile).
- **Tech**: `rasterio` for georef; `affine.Affine` to map pixels→map in later stages.

### `rmi/preprocessing.py`
- **Purpose**: Normalize contrast and mitigate shadows.
- **Tech**: OpenCV CLAHE, Gaussian blur, optional illumination-invariant transform.
- **Functions**:
  - `to_gray(img)`, `clahe(gray)`, `normalize(gray) -> gray_norm`.

### `rmi/seg_infer.py`
- **Purpose**: Load a **SegFormer** checkpoint and run semantic segmentation.
- **Tech**: 🤗 `transformers` with `SegformerForSemanticSegmentation`.
- **Notes**:
  - Slices big images into 1024 tiles, stitches logits with overlap.
  - Applies softmax → per-class probability maps; you can store debug masks to `data/outputs/masks_debug/`.

### `rmi/arrow_infer.py`
- **Purpose**: Run **YOLOv8-seg** for arrow instances.
- **Tech**: `ultralytics.YOLO` inference with `conf`, `iou`, `imgsz=1024`.
- **Output**: For each instance: polygon mask, bbox, class, confidence. Compute PCA to get **heading angle**.

### `rmi/postprocess.py`
- **Purpose**: Class-specific cleanup of segmentation masks.
- **Tech**: `scikit-image` morphology:
  - Opening/closing to remove specks/bridges.
  - Thin/line-emphasize kernels for lanes.
  - Threshold tuning per class (e.g., logits > 0.5 for lanes, 0.6 for hatched).

### `rmi/vectorize.py`
- **Purpose**: Convert cleaned rasters to precise **vectors**.
- **Algorithms**:
  - **Skeletonization** (Zhang–Suen or medial axis) for lanes → polyline seeds.
  - **RANSAC** or spline fitting (subpixel refinement) → smooth **centerlines**.
  - **Douglas–Peucker** simplification with ε in px (scaled by GSD).
  - **Min-area rectangle** for stop bars.
  - **Stripe periodicity** (1-D FFT or autocorr) to recognize crosswalks.
- **Output layers**:
  - `lane_centerline` (polyline; attr: `type={dashed,solid}`, `width`, `conf`)
  - `lane_edge_solid` (polyline)
  - `stop_bar` (polyline/rect)
  - `crosswalk` (polygon)
  - `hatched_area` (polygon)
  - `arrow` (point + `theta` + `type` + `conf`)

### `rmi/topology.py`
- **Purpose**: Build a **lane graph** and assign **purpose/intent**.
- **Steps**:
  1. Construct a graph where nodes are junctions (degree ≠ 2) and edges are centerline segments.
  2. Classify edges by proximity to `lane_edge_solid` vs between parallel centerlines → boundary vs divider (dashed/solid already known).
  3. Intersections: detect low-texture junction polygons (or simply use graph nodes with high degree).
  4. Attach arrows to nearest inbound edge by heading & distance → set `turn_intent`.
  5. Stop bars that intersect an inbound edge → `control=stop`.
- **Tech**: `networkx` (optional) to keep lane graph; `shapely.ops.snap` to close tiny gaps.

### `rmi/styles.py`
- **Purpose**: Generate **visual overlay** on the original image.
- **Tech**: OpenCV drawing primitives:
  - Render dashed patterns by sampling along polylines at a known **meter pattern** (convert px ↔ m using `meta.transform`).
  - Draw arrows as rotated vector glyphs (simple white arrows in a small canvas, then warp & blend).
- **Also**: a `style_mapbox()` helper returning a style dict for web/Mapbox later if needed.

### `rmi/metrics.py`
- **Purpose**: Quantify “looks perfect.”
- **Metrics**:
  - **Vector hit rate**: GT line length covered within 0.5 m buffer.
  - **Continuity**: breaks per 100 m.
  - **Heading error** for lane edges (median |Δθ|).
  - **Arrow F1** at IoU ≥ 0.5.
- **Tech**: shapely buffers/intersections; basic precision/recall.

### `rmi/infer.py`
- **Purpose**: The **single entrypoint** for batch inference.
- **Flow**:
  1. Read (and tile) image(s) with `io.py`.
  2. Run `seg_infer` → class probabilities → `postprocess`.
  3. Run `arrow_infer` → instances + headings.
  4. Vectorize all classes with `vectorize`.
  5. Run `topology` to assign intents and clean topology.
  6. Save **GeoJSON** per layer to `data/outputs/vectors/` and an overlay PNG to `data/outputs/overlays/`.
- **CLI**:
  ```bash
  python -m rmi.infer     --input data/raw     --seg-weights data/models/segformer/checkpoint.pt     --yolo-weights data/models/yolo/best.pt     --out data/outputs     --tile 1024 --overlap 0.15
  ```

---

## 6) Training Components

### `training/dataset.py`
- **Purpose**: Load imagery + masks for segmentation training.
- **Implements**:
  - `RmiSegDataset`: reads tiles &

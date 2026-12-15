# VisionGuard — Industrial Visual Anomaly Detection & Defect Localization

**VisionGuard** is an unsupervised, normal-only industrial visual inspection system that learns spatial patch distributions from defect-free product images and detects/localizes anomalies using **ResNet-18**, **ViT-B/16**, and **DINOv2 ViT-S/14** feature extractors, **greedy coreset memory-bank compression**, **FAISS nearest-neighbor search**, **pixel-level evaluation (Image AUROC, Pixel AUROC, AUPRO, Pixel IoU, F1)**, **MLflow experiment tracking**, a **FastAPI** inference backend with **SQLAlchemy (PostgreSQL / SQLite)** history, and a **Streamlit** inspection dashboard.

---

## Architecture

```text
Input Image
   │
   ▼
Preprocessing (RGB, float32 [0,1], Target Resize, ImageNet Normalization)
   │
   ▼
Pretrained Feature Extractor (eval + no_grad)
   ├── ResNet-18      (layer2 + layer3 -> 16x16 grid, 384-d, 128x128 input)
   ├── ViT-B/16       (encoder excl. CLS -> 14x14 grid, 768-d, 224x224 input)
   └── DINOv2 ViT-S/14(intermediate    -> 16x16 grid, 384-d, 224x224 input)
   │
   ▼
L2-Normalized Spatial Patch Embeddings
   │
   ▼
Normal Feature Memory Bank (Full / Random / Greedy Coreset)
   │
   ▼
Nearest-Neighbor Search (PyTorch cdist or FAISS FlatL2 / IVFFlat / HNSWFlat)
   │
   ├──► Image Anomaly Score (max patch distance) ──► Normal / Anomaly (Val-95th Threshold)
   └──► Upsampled Anomaly Heatmap & Binary Mask  ──► Overlay & Localization Metrics
```

### Repository Structure

```text
vision_guard/
├── configs/
│   ├── default.yaml
│   ├── resnet18.yaml
│   ├── vit_b16.yaml
│   └── dinov2_vits14.yaml
├── src/
│   ├── api/            # FastAPI app, routes, Pydantic schemas, InferenceService
│   ├── anomaly/        # Memory bank, greedy coreset, FAISS indices, scoring, heatmaps
│   ├── data/           # MVTec AD loader (15 categories + GT masks), preprocessing & validation
│   ├── db/             # SQLAlchemy ORM + DatabaseManager (PostgreSQL / SQLite)
│   ├── evaluation/     # Image metrics, Pixel AUROC/F1/IoU/AUPRO, robustness, failure analysis
│   ├── models/         # ResNet18, ViT-B/16, DINOv2 ViT-S/14 extractors & registry
│   ├── tracking/       # MLflow experiment tracker
│   └── utils/          # YAML/env config, deterministic seeding, device & logging helpers
├── frontend/
│   └── app.py          # Streamlit dashboard (Inspection, Visualization, Analytics, Comparison)
├── scripts/
│   ├── train_memory_bank.py  # Build & save normal memory banks + val-calibrated thresholds
│   ├── evaluate.py           # Multi-category eval, coreset ablation, robustness, failure analysis
│   └── benchmark.py          # PyTorch cdist vs FAISS index speed & accuracy benchmark
├── tests/              # Pytest unit, integration, and FastAPI endpoint tests
├── Dockerfile
├── docker-compose.yml  # API + Streamlit + PostgreSQL + MLflow
├── pyproject.toml      # Ruff & Pytest configuration
├── requirements.txt
└── .env.example
```

---

## Key Engineering Highlights & Audit Fixes

During the migration from the exploratory notebook (`Untitled44.ipynb`) to modular production code, the following methodological and engineering improvements were implemented:

1. **Zero Data Leakage & Deterministic Splits:** Normal training data is sorted deterministically and split 80/20 (`random_state=42`) into memory-bank construction (`train`) and threshold calibration (`val`). Test images and ground-truth masks are strictly isolated.
2. **Correct Ground-Truth Mask Resizing:** Ground-truth binary masks (`ground_truth/<defect>/*_mask.png`) are resized strictly with `NEAREST` interpolation (`resize_mask_nearest`) rather than bilinear interpolation to prevent distorting defect boundaries.
3. **FAISS Distance Calibration:** `faiss.IndexFlatL2`, `IndexIVFFlat`, and `IndexHNSWFlat` return **squared** L2 distances; `FaissNearestNeighborIndex` converts these back to Euclidean L2 distances via `sqrt(max(d2, 0))` so scores and validation thresholds match PyTorch `torch.cdist` within float32 precision (`max_abs_diff ≈ 0.0`).
4. **Chunked PyTorch Scoring & Coreset Compression:** `AnomalyScorer` chunks `torch.cdist` queries to bound memory usage, and `coreset.py` implements incremental greedy farthest-point (k-center) selection with optional random projection.
5. **macOS OpenMP Guard:** On macOS ARM64 (`darwin`), `torch` and `faiss-cpu` ship separate `libomp.dylib` runtimes; `src/__init__.py` and `src/anomaly/faiss_index.py` guard thread initialization so PyTorch and FAISS run safely in the same process.
6. **Frontend Choice (`Project.md` Alignment):** `Project.md` mentions React in early overview tables and Streamlit in the detailed dashboard specification; this implementation provides the **Streamlit** dashboard (`frontend/app.py`) matching the detailed 4-screen spec and Docker Compose architecture.

---

## Setup & Installation

### 1. Create Virtual Environment & Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

### 2. Dataset Setup (MVTec AD)

Download the MVTec Anomaly Detection dataset (`~4.91 GB`, licensed under CC BY-NC-SA 4.0) from [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) or Kaggle (`ipythonx/mvtec-ad`) and extract it under `./data/mvtec-ad/` so the structure is:

```text
data/mvtec-ad/
├── bottle/
│   ├── train/good/*.png
│   ├── test/{good,broken_small,broken_large,contamination}/*.png
│   └── ground_truth/{broken_small,broken_large,contamination}/*_mask.png
├── cable/
...
```

---

## Usage

### 1. Build Normal Feature Memory Banks

```bash
# Build ResNet-18 memory bank for bottle using 25% greedy coreset
python -m scripts.train_memory_bank \
  --data-dir ./data/mvtec-ad \
  --models resnet18 \
  --categories bottle \
  --sampling-method coreset \
  --ratio 0.25

# Build all 3 models across all available MVTec categories
python -m scripts.train_memory_bank --data-dir ./data/mvtec-ad --models all
```

Artifacts are written to `artifacts/memory_banks/<model>/<category>.{pt,json}`.

### 2. Run Full Evaluation (Image + Pixel + AUPRO + Coreset + Robustness + Failure Analysis)

```bash
python -m scripts.evaluate \
  --data-dir ./data/mvtec-ad \
  --models all \
  --backend faiss_flat \
  --run-coreset-ablation \
  --run-robustness
```

Outputs saved under `results/`:
- `multicategory_results.csv` — Per-category Image AUROC, Image F1, Pixel AUROC, AUPRO, Pixel F1, Pixel IoU, latency, memory.
- `model_comparison.csv` — Mean metrics grouped by architecture.
- `memory_bank_experiments.csv` — Coreset vs random subsampling ratios (`1.0`, `0.5`, `0.25`, `0.10`, `0.05`).
- `robustness_results.csv` — Perturbation sweep (`Original`, `Low Brightness (0.5x)`, `Gaussian Noise`, `Gaussian Blur`, `90° Rotation`).
- `failure_analysis/<model>/<category>/` — `failure_summary.json` and `failure_cases.png` (FP, FN, lowest-IoU samples).

### 3. Benchmark PyTorch vs FAISS Nearest-Neighbor Search

```bash
python -m scripts.benchmark --bank-size 10000 --query-size 1024 --embed-dim 384
```

### 4. Run FastAPI Inference Backend & Streamlit Dashboard

Terminal 1 (FastAPI):
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Terminal 2 (Streamlit):
```bash
streamlit run frontend/app.py --server.port 8501
```

Key API endpoints (`http://localhost:8000/docs`):
- `GET /health` — Service health, compute device, loaded models, available memory banks.
- `GET /models` — Supported architectures, dimensions, categories, and distance backends.
- `POST /predict` — Multipart image inspection returning JSON (`inspection_id`, `prediction`, `anomaly_score`, `threshold`, `processing_time_ms`, `heatmap_url`, `overlay_url`, `mask_url`, `original_url`).
- `POST /predict/batch` — Multi-image batch inspection.
- `GET /inspections` & `GET /inspections/{id}` — Persisted inspection history.
- `GET /metrics` — Aggregate inspection analytics.
- `GET /artifacts/{filename}` — Serves generated PNG visualizations.

### 5. Docker Compose Deployment

```bash
docker compose up --build
```

Services:
- FastAPI API: `http://localhost:8000`
- Streamlit Dashboard: `http://localhost:8501`
- MLflow UI: `http://localhost:5000`
- PostgreSQL: `localhost:5432`

---

## Testing & Linting

```bash
ruff check .
pytest -v
```

---

## Preliminary Notebook Reference Results (`bottle`, CPU Colab)

From `Untitled44.ipynb` (single category `bottle`, 83 test images, image-level AUROC only, CPU timing):

| Model | Image AUROC | Inference (ms/img) | Memory Bank (MB) | Val 95th Threshold |
|---|---:|---:|---:|---:|
| ResNet-18 | 1.0000 | 353.35 | 62.62 | 0.3752 |
| ViT-B/16 | 1.0000 | 993.28 | 95.89 | 0.6625 |
| DINOv2 ViT-S/14 | 0.9984 | 505.92 | 62.62 | 0.4880 |

*Note: Multi-category, pixel-level (Pixel AUROC / AUPRO / IoU), coreset, and GPU benchmarks on the full MVTec AD dataset require downloading the 4.91 GB MVTec AD dataset and pretrained weights.*

---

## Known Limitations

- The full MVTec AD dataset (`4.91 GB`) and pretrained DINOv2/ResNet/ViT weights are not bundled in the repository and must be downloaded separately.
- Image-level and pixel-level thresholds (`95th` / `99th` percentile) are calibrated on normal validation samples; optimal operating points in production depend on target false-alarm tolerance.
- MVTec AD is licensed under CC BY-NC-SA 4.0 (non-commercial research use unless separately licensed).

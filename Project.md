# VisionGuard — Project Context

> **Transformer-Based Industrial Anomaly Detection and Defect Localization**

## 1. Project Overview

**VisionGuard** is a computer vision project focused on detecting industrial product defects using normal-only anomaly detection.

The system learns the visual patterns of defect-free products and identifies unusual regions in unseen images. It generates anomaly heatmaps to highlight potentially defective areas.

The project compares three feature extraction architectures:

1. ResNet18 — CNN baseline
2. ViT-B/16 — Vision Transformer
3. DINOv2 ViT-S/14 — Self-supervised pretrained vision transformer

The anomaly detection approach uses a PatchCore-style feature memory bank and nearest-neighbour distance scoring.

### Main objective

Build a technically rigorous, reproducible, and portfolio-ready ML project demonstrating:

- Deep learning and computer vision fundamentals.
- CNN and Vision Transformer architectures.
- Pretrained foundation model feature extraction.
- Normal-only anomaly detection.
- Defect localization using anomaly heatmaps.
- Model evaluation and benchmarking.
- Memory and inference optimization.
- Production-oriented ML deployment.

---

## 2. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Development environment | Google Colab |
| Deep learning | PyTorch |
| Image processing | OpenCV, Pillow |
| Model architectures | ResNet18, ViT-B/16, DINOv2 |
| Feature matching | PyTorch, torch.cdist |
| Evaluation | Scikit-learn |
| Dataset | MVTec AD |
| Visualization | Matplotlib, Seaborn |
| Experiment tracking | MLflow (planned) |
| Backend | FastAPI (planned) |
| Frontend | React (planned) |
| Database | PostgreSQL (planned) |
| Deployment | Docker (planned) |

---

## 3. Dataset

### MVTec Anomaly Detection Dataset

Official dataset: https://www.mvtec.com/research-teaching/datasets/mvtec-ad

MVTec AD contains 15 industrial object and texture categories with defect-free training images, normal and defective test images, and pixel-level ground-truth masks.

**Current category:** `bottle`

### Current dataset statistics

| Split | Images | Description |
|---|---:|---|
| Training | 167 | Normal images |
| Validation | 42 | Normal images |
| Testing | 83 | Normal and defective images |

Test distribution:

| Class | Images |
|---|---:|
| Good | 20 |
| Broken small | 22 |
| Broken large | 20 |
| Contamination | 21 |
| **Total** | **83** |

The original training set contains 209 normal images, split into 167 training and 42 validation images using `random_state=42`.

### Dataset preprocessing

- Load images as RGB.
- Resize images to 128 × 128 for the initial ResNet pipeline.
- Convert images to float32 tensors.
- Normalize pixel values to [0, 1].
- Use ImageNet normalization for pretrained ViT and DINOv2 inputs.
- Resize transformer inputs to 224 × 224.

Tensor formats:

- Individual image: `(3, 128, 128)`
- Batch: `(B, 3, 128, 128)`

---

## 4. Current Model Architecture

### Overall pipeline

```text
Input Product Image
        |
        v
Image Preprocessing
        |
        v
Pretrained Feature Extractor
        |
        +------------------+
        |                  |
     ResNet18            ViT-B/16
        |                  |
        |                DINOv2
        |                  |
        +------------------+
                 |
                 v
         Spatial Patch Features
                 |
                 v
        L2 Feature Normalization
                 |
                 v
       Normal Feature Memory Bank
                 |
                 v
       Nearest-Neighbour Search
                 |
                 v
        Patch Anomaly Scores
                 |
          +------+------+
          |             |
          v             v
     Image Score    Anomaly Heatmap
          |             |
          v             v
     Defect Alert   Defect Localization
```

### Feature extractors

#### A. ResNet18

- CNN baseline.
- Hooks are used on layer2 and layer3.
- Features are combined into 384-dimensional spatial descriptors.
- Current feature grid: 16 × 16.

#### B. ViT-B/16

- Pretrained Vision Transformer.
- Input resolution: 224 × 224.
- Patch size: 16 × 16.
- Spatial feature grid: 14 × 14.
- Feature dimension: 768.

#### C. DINOv2 ViT-S/14

- Pretrained self-supervised vision transformer.
- Input resolution: 224 × 224.
- Patch size: 14 × 14.
- Spatial feature grid: 16 × 16.
- Feature dimension: 384.

**Important:** These are pretrained feature extractors. The project implements the anomaly detection and memory-bank pipeline; it does not train DINOv2 from scratch.

---

## 5. Anomaly Detection Method

The project implements a PatchCore-style nearest-neighbour anomaly detection approach.

### Step 1: Feature extraction

Extract spatial patch embeddings from normal training images.

### Step 2: Feature normalization

Apply L2 normalization to feature vectors.

### Step 3: Memory bank creation

Store normal patch embeddings in a feature memory bank.

### Step 4: Nearest-neighbour distance

For every patch in a test image, calculate its nearest-neighbour distance against the normal memory bank.

Conceptually:

\[
d_i = \min_{m \in M} \|q_i-m\|_2
\]

Where:

- \(q_i\): Test patch embedding.
- \(M\): Normal feature memory bank.
- \(d_i\): Anomaly score for the patch.

### Step 5: Image-level anomaly score

Use the maximum patch anomaly score as the initial image-level score:

\[
S_{\text{image}} = \max_i d_i
\]

### Step 6: Heatmap generation

- Reshape patch anomaly scores into a spatial grid.
- Upsample the grid to image resolution.
- Overlay the anomaly heatmap on the original image.

Higher anomaly scores indicate regions that differ more from the learned normal feature distribution.

---

## 6. Current Experimental Results

Current results for the `bottle` category:

| Model | Image AUROC | Latency (ms/image) | Memory Bank |
|---|---:|---:|---:|
| ResNet18 | 1.0000 | 262.13 | 62.62 MB |
| ViT-B/16 | 1.0000 | 1020.31 | 95.89 MB |
| DINOv2 ViT-S/14 | 0.9984 | 465.38 | 62.62 MB |

### Initial observations

- ResNet18 currently has the lowest measured inference latency.
- ViT-B/16 has the highest measured latency and memory usage.
- DINOv2 achieves a competitive image-level AUROC.
- All three models perform strongly on the current bottle test split.

### Important limitations

These are preliminary results, not final benchmark conclusions.

- The current evaluation uses only one category.
- The test set contains 83 images.
- The runtime measurements were collected in a CPU Colab environment.
- Image-level AUROC does not measure localization quality.
- Performance must be reevaluated using consistent GPU benchmarking and pixel-level metrics.

Do not claim that one architecture is universally superior based on these results.

---

## 7. Robustness Experiments

A robustness benchmark has been implemented using 25% subsampled memory banks.

Current transformations:

1. Original image.
2. Low brightness (0.5×).
3. Gaussian noise.
4. Gaussian blur.
5. 90-degree rotation.

Models being compared:

- ResNet18
- ViT-B/16
- DINOv2 ViT-S/14

Results are stored in `robustness_df`.

**Next action:** Confirm that the benchmark has finished, inspect its results, and export them to CSV.

---

## 8. Current Implementation Status

| Component | Status |
|---|---|
| Google Colab environment | Completed |
| MVTec AD download | Completed |
| Bottle category loading | Completed |
| Train/validation split | Completed |
| ResNet18 feature extraction | Completed |
| ViT-B/16 feature extraction | Completed |
| DINOv2 feature extraction | Completed |
| Normal feature memory banks | Completed |
| Nearest-neighbour anomaly scoring | Completed |
| Image-level AUROC | Completed |
| Anomaly heatmap visualization | Completed |
| Robustness benchmark | Implemented; results to verify |
| Pixel-level evaluation | Pending |
| AUPRO evaluation | Pending |
| Memory-bank optimization | Pending |
| Multiple-category evaluation | Pending |
| Failure analysis | Pending |
| MLflow experiment tracking | Pending |
| FastAPI backend | Pending |
| React dashboard | Pending |
| Docker deployment | Pending |
| Final documentation | Pending |

---

## 9. Next Development Priorities

Work in this order. Do not start frontend development before the core evaluation is reliable.

### Priority 1: Audit the existing implementation

Review:

- Dataset split and possible leakage.
- Feature extraction dimensions.
- Correct exclusion of CLS tokens from spatial patch grids.
- ResNet layer2/layer3 feature alignment.
- ImageNet preprocessing consistency.
- Memory-bank construction.
- Nearest-neighbour distance calculations.
- Image-score calculation.
- Correct use of `model.eval()` and `torch.no_grad()`.

### Priority 2: Pixel-level evaluation

Use MVTec ground-truth masks to calculate:

- Pixel AUROC.
- Pixel F1.
- AUPRO.
- Image-level F1.

Ensure binary masks use nearest-neighbour resizing and anomaly maps use an appropriate continuous interpolation method.

### Priority 3: GPU benchmarking

Switch Google Colab to an NVIDIA GPU if available.

Benchmark:

- Feature extraction latency.
- Nearest-neighbour search latency.
- End-to-end inference latency.
- Peak GPU memory.
- Memory-bank storage.

Use warm-up iterations and CUDA synchronization when timing GPU operations.

### Priority 4: Memory-bank optimization

Compare:

- Full memory bank.
- Random sampling.
- Coreset selection.

Measure the trade-off between:

- AUROC.
- Memory consumption.
- Inference latency.

### Priority 5: Multiple categories

Expand from `bottle` to:

1. bottle
2. capsule
3. metal_nut
4. tile
5. screw
6. cable

Maintain an independent normal memory bank for each category.

### Priority 6: Failure analysis

Inspect:

- False positives.
- False negatives.
- Incorrect localization.
- Small defects.
- Texture variations.
- Robustness under image perturbations.

Save representative examples and explain why the models fail.

### Priority 7: Experiment tracking

Integrate MLflow to track:

- Model architecture.
- Dataset category.
- Input resolution.
- Feature dimensions.
- Memory-bank size.
- AUROC and localization metrics.
- Latency and memory usage.
- Experiment configuration.

### Priority 8: Production application

After the ML pipeline is reliable, build:

**FastAPI backend**
- Upload an image.
- Select a product category.
- Run anomaly detection.
- Return anomaly score.
- Return heatmap.
- Return predicted status.

**React frontend**
- Image upload.
- Original image preview.
- Anomaly heatmap visualization.
- Model comparison.
- Inference results.

**Deployment**
- Dockerize the application.
- Document setup and inference.
- Provide reproducible configuration.

---

## 10. Proposed Repository Structure

```text
VisionGuard/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_resnet_baseline.ipynb
│   ├── 03_vit_experiments.ipynb
│   ├── 04_dinov2_experiments.ipynb
│   ├── 05_pixel_evaluation.ipynb
│   └── 06_robustness_analysis.ipynb
│
├── src/
│   ├── data/
│   │   └── mvtec_loader.py
│   │
│   ├── models/
│   │   ├── resnet_extractor.py
│   │   ├── vit_extractor.py
│   │   └── dinov2_extractor.py
│   │
│   ├── anomaly/
│   │   ├── memory_bank.py
│   │   ├── nearest_neighbor.py
│   │   └── heatmap.py
│   │
│   ├── evaluation/
│   │   ├── image_metrics.py
│   │   ├── pixel_metrics.py
│   │   └── robustness.py
│   │
│   └── utils/
│       └── config.py
│
├── results/
│   ├── model_comparison.csv
│   ├── robustness_results.csv
│   ├── memory_bank_experiments.csv
│   └── multicategory_results.csv
│
├── backend/
├── frontend/
├── configs/
├── tests/
├── requirements.txt
├── README.md
└── VISIONGUARD_CONTEXT.md
```

---

## 11. Research and Portfolio Differentiators

The final project should demonstrate more than simply loading a pretrained model.

Key differentiators:

1. **CNN vs Transformer comparison:** Compare ResNet18, ViT-B/16 and DINOv2 under a consistent evaluation protocol.
2. **Normal-only learning:** Build anomaly detection without using defective training examples.
3. **Custom anomaly pipeline:** Implement feature memory banks and nearest-neighbour patch scoring.
4. **Defect localization:** Generate heatmaps and evaluate them against ground-truth masks.
5. **Robustness testing:** Evaluate performance under controlled image perturbations.
6. **Memory optimization:** Compare full memory banks, random sampling and coreset selection.
7. **Reproducible experiments:** Use MLflow and saved configurations.
8. **Production implementation:** Expose the trained pipeline through FastAPI and React.

---

## 12. Technical and Reporting Rules

Follow these rules throughout development:

- Never fabricate experimental results.
- Clearly distinguish measured results from expected results.
- Do not use test data to construct the normal memory bank.
- Do not tune thresholds on test labels.
- Keep validation and test sets separate.
- Use the same evaluation protocol across architectures.
- Record hardware and software versions.
- Document preprocessing and feature dimensions.
- Report both image-level and pixel-level performance.
- Include failure cases and limitations.
- Describe DINOv2 accurately as a pretrained feature extractor.
- Check the MVTec AD CC BY-NC-SA 4.0 license before redistributing dataset images or using the dataset commercially.

---

## 13. How an AI Assistant Should Help With This Project

When continuing work on VisionGuard:

1. First understand the existing notebook and implementation.
2. Do not unnecessarily rewrite completed components.
3. Explain the intuition behind each technical step.
4. Provide code compatible with Google Colab and the existing variable names.
5. Identify bugs and methodological issues before suggesting new features.
6. Prioritize evaluation quality over frontend polish.
7. Explain tensor shapes and data flow clearly.
8. Help produce interview-ready explanations for every design decision.
9. Keep a record of actual experimental results.
10. Recommend the next smallest actionable task instead of overwhelming the project with unrelated features.




/// imprvoemente suggested by Chatgpt


For 2027 fresher hiring, I would turn this notebook into an **end-to-end AI engineering project**, not just another computer vision notebook.

Your current project already has a good foundation:

- ResNet-18, ViT-B/16 and DINOv2.
- Unsupervised anomaly detection.
- Patch embeddings and nearest-neighbour memory banks.
- Anomaly heatmaps.
- Robustness experiments.
- Image-level AUROC comparison.

But there is a difference between a project that demonstrates you understand ML and a project that demonstrates you can **build, evaluate, deploy and maintain an AI system**.

That second capability is what I would target.

# **1. My recommended project direction**

Recommended direction

# **IndustrialSight AI**

**An intelligent industrial visual inspection system using foundation models and memory-efficient anomaly detection.**

[AI in Production Lines: Computer Vision for Quality Inspection | Abdurrahman Tunç posted on the topic | LinkedIn](https://images.openai.com/static-rsc-4/ajdq5J52ojA6efugCAkZLvIExXACbm2lfqwip7FENhQYqF12j4eiWcpa_RZO94_OQOQE9PL7cjBelVqIjCgLymXRBsqPmednWmFA7lujPwPXqQsBm7qaySDbewBIzwhBaSSGFP6cs5uqwNtN87GvdRi7dXtikO8GtciA4vnECOY?purpose=inline)

[Visual Anomaly Detection with Anomalib: A Hands-On Guide \[2026\] | Datature Blog](https://images.openai.com/static-rsc-4/LI6_JiHr83VinqiITRGDRDs_6KVGLWIBsK_PlPAxDnvmXjNYC5fOkDiZsmGAou2E5iVaCJrtiOZF1pUieLyjjRN9Fh2spOmldawM0cla4Q8p__hXtpl1apQA9ie4wiS1zSkc4BOFSkVj4o6LszHyorA9PX6JFtI0Eif2DX5o1tE?purpose=inline)

[How to Choose the Right AI Visual Inspection System | Ombrulla](https://images.openai.com/static-rsc-4/jqT7bYe6_RxR16wKCtXpmoYkgIgoZGKRohfVr6W9ywWcORc0raakvj5f1xRtLjzrY-CmISYz4r7ZqOFKP5_5BMi8Qz4UT_GqD8FQwKC8LymjZXSkl2SY5q_-1FiRfgCLsNOx_CwLdgPMg0c_WXGVRiAAIW7b2tJRYaMuMYrl7I4?purpose=inline)

15

**What it does**

A factory operator uploads an image of a manufactured product. Your system:

1. Identifies whether the product looks normal or anomalous.
2. Highlights suspicious regions.
3. Gives an anomaly confidence score.
4. Explains which regions caused the anomaly decision.
5. Stores inspection results for later analysis.
6. Provides an API for integration with manufacturing software.

**Core technologies**

Python · PyTorch · DINOv2 · ResNet · FAISS · FastAPI · PostgreSQL · Docker · MLflow

I would build this around your existing code rather than starting from scratch.

# **2. The 8 implementations I recommend**

These are ranked by how much they improve the project's technical and recruitment value.

## **Priority 1 — Evaluate all 15 MVTec categories**

Must implement

Currently:

```
sample_cat = "bottle"
```

This limits the experiment to one product category.

Change the pipeline to:

```
CATEGORIES = [    "bottle", "cable", "capsule", "carpet",    "grid", "hazelnut", "leather", "metal_nut",    "pill", "screw", "tile", "toothbrush",    "transistor", "wood", "zipper"]results = []for category in CATEGORIES:    print(f"Evaluating: {category}")    # Load normal training images    # Build normal feature memory bank    # Extract validation features    # Extract test features    # Calculate image-level metrics    # Calculate pixel-level metrics    results.append({        "category": category,        "model": model_name,        "image_auroc": image_auroc,        "pixel_auroc": pixel_auroc    })
```

Make the category processing reusable rather than copying notebook cells 15 times.

**What you gain:**

- Multi-category evaluation.
- More credible experimental results.
- Better understanding of model generalization.
- A much stronger comparison of CNNs and vision transformers.

Your final result should include mean performance across all categories, not just bottle.

## **Priority 2 — Implement pixel-level anomaly evaluation**

Must implement

This is probably the most important ML improvement after multi-category evaluation.

Currently, your project generates heatmaps but doesn't quantitatively establish whether those heatmaps correctly identify defect pixels.

Implement:

| Metric      | Purpose                              |
| ----------- | ------------------------------------ |
| Image AUROC | Detect defective images              |
| Pixel AUROC | Identify defective pixels            |
| AUPRO       | Evaluate anomaly-region localization |
| Pixel IoU   | Measure predicted-mask overlap       |
| F1-score    | Measure pixel classification quality |

Use MVTec ground-truth masks.

For example:

[Visual Anomaly Detection with Anomalib: A Hands-On Guide \[2026\] | Datature Blog](https://images.openai.com/static-rsc-4/LI6_JiHr83VinqiITRGDRDs_6KVGLWIBsK_PlPAxDnvmXjNYC5fOkDiZsmGAou2E5iVaCJrtiOZF1pUieLyjjRN9Fh2spOmldawM0cla4Q8p__hXtpl1apQA9ie4wiS1zSkc4BOFSkVj4o6LszHyorA9PX6JFtI0Eif2DX5o1tE?purpose=inline)

[Abnormal Discrepancy-Guided Knowledge Distillation for Image Anomaly Detection](https://images.openai.com/static-rsc-4/5Sa_f7C4wR68mBTigPY5bjgWeYQBciA3nyMs_tq334nfUrTtRVw4h06OvizHYYq9v39TddbtmyWrRPKqfUjouLj8QMh7y_KTXQKVSvRZsR5Ne324KCV8awbYgrqsrAb7a4iNEgrgFP9P1h3AeHn0t8BFwij_hI_ThVjmeeU95Ao?purpose=inline)

[深度工业图像异常检测调查|Deep Industrial Image Anomaly Detection: A Survey_工业异常检测-CSDN博客](https://images.openai.com/static-rsc-4/n76bWp1teoRm0yJygjNLrMrh-4jIpPzP1vh4m89OWTY7TABs7V67PDRwvLJxo0fABffdBj1AEBNuYn73mB3eG_iZgd9ed6aHzPvZlsm4IrOmY1fGBInlnrB-R2HpRwGomHXttAJjFd_Z8ax8QHINfXL1LHT7te5BaqonXDEhVzA?purpose=inline)

9

Your output should compare:

- Original image.
- Ground-truth defect mask.
- ResNet heatmap.
- ViT heatmap.
- DINOv2 heatmap.
- Binary predicted defect mask.

Important: Resize ground-truth masks using nearest-neighbour interpolation, not bilinear interpolation. Otherwise, the binary boundaries can become distorted.

## **Priority 3 — Implement FAISS-based memory-bank search**

Must implement

This is a valuable engineering improvement.

Currently:

```
dists = torch.cdist(    query_patches,    memory_bank)min_dists = dists.min(dim=1)[0]
```

This compares every query patch with every memory-bank vector.

As your dataset grows, this becomes computationally expensive.

Implement FAISS for efficient nearest-neighbour search.

**Current approach**

Query patches

Compare against every memory-bank vector

Find minimum distance

**Improved approach**

Query patches

FAISS nearest-neighbour index

Retrieve nearest normal features

Start with:

```
import faissimport numpy as npfeatures = memory_bank.detach().cpu().numpy()features = features.astype("float32")index = faiss.IndexFlatL2(features.shape[1])index.add(features)distances, indices = index.search(    query_features.astype("float32"),    k=1)anomaly_scores = distances[:, 0]
```

This is an exact nearest-neighbour index, so you can initially compare it against your existing PyTorch implementation.

Then investigate:

- `IndexFlatL2`
- `IndexIVFFlat`
- `IndexHNSWFlat`

Benchmark accuracy, latency, index size and memory consumption.

**Important:** FAISS `IndexFlatL2` returns squared L2 distances, whereas your PyTorch implementation returns Euclidean distances. For ranking-based AUROC, this monotonic transformation preserves rankings, but thresholds and reported scores must be recalibrated.

## **Priority 4 — Implement memory-bank coreset selection**

Strong differentiator

This is an especially good extension of your existing approach.

Right now you store every normal patch:

\\[ M = 167 \times 256 = 42,752 \\]

Instead, investigate whether you can retain only representative normal patches.

For example:

- Full memory bank: 100%.
- Reduced memory bank: 50%.
- Reduced memory bank: 25%.
- Reduced memory bank: 10%.
- Reduced memory bank: 5%.

Use greedy farthest-point sampling or another well-documented coreset method.

Your experiment should answer:

**Can we reduce memory-bank storage by 90% while retaining comparable anomaly detection performance?**

Measure:

- AUROC difference.
- Pixel-level localization difference.
- Memory reduction.
- Index construction time.
- Inference latency.

This creates a genuine experimental question instead of merely adding another pretrained model.

## **Priority 5 — Build a FastAPI inference service**

Must implement for AI/backend roles

This is where I would make your project stand out for both AI Engineer and Backend Engineer internships.

Currently, the project lives inside a Jupyter notebook.

Move the inference pipeline into reusable Python modules and expose it through FastAPI.

Suggested endpoints:

| Endpoint                | Function                     |
| ----------------------- | ---------------------------- |
| `GET /health`           | Service health               |
| `GET /models`           | Available feature extractors |
| `POST /predict`         | Inspect one image            |
| `POST /predict/batch`   | Inspect multiple images      |
| `GET /inspections/{id}` | Retrieve previous inspection |
| `GET /metrics`          | Model and service metrics    |

Example API request:

```
POST /predict
Content-Type: multipart/form-data
```

Upload a bottle image and select a model.

Example response:

```
{
  "inspection_id": "insp_1024",
  "category": "bottle",
  "model": "dinov2",
  "prediction": "anomaly",
  "anomaly_score": 0.82,
  "threshold": 0.48,
  "processing_time_ms": 125,
  "heatmap_url": "/artifacts/insp_1024.png"
}
```

These values are illustrative, not measured results.

Your inference service should:

1. Validate image format and size.
2. Load the selected model.
3. Apply exactly the same preprocessing used during evaluation.
4. Extract patch embeddings.
5. Query the memory bank.
6. Calculate anomaly scores.
7. Generate heatmaps.
8. Return structured results.

**Important engineering detail:** Load models and memory banks once when the service starts, not for every API request.

Use Pydantic response schemas, proper exception handling, and structured logging.

## **Priority 6 — Build an interactive inspection dashboard**

Portfolio differentiator

A recruiter should be able to understand your project in 30 seconds without reading your entire notebook.

Build a small Streamlit frontend connected to your FastAPI backend.

[Voidsolution | Interactive AI Prototypes & Tech Demos](https://images.openai.com/static-rsc-4/7DgjbtccTQ0CkAHRGKrcmZF_v6LTvGS38it-GC_otlZKig8lwYBZNfqOrQVJUhI7Ckb-32kLh091KU1GPQdUbQZMg4w4Hdtf93P4sWZ5ryEbOyL_0LxCsc89v8rwJtcy4PKU8P0NbvE947a9MzSCvqX9egLTr7dkszX957Sr62Y?purpose=inline)

[View anomaly model results](https://images.openai.com/static-rsc-4/bNcgRlquNJpM_rbzBRdh_mdWDfaXoRQM1bY14_bcfPcSXz-YcfDblTNl16bsH8CqU1VkEUW4P_GdfjwEjJhonz8B7EATW6gDLuoXmA4XMQlnNLq1Q0b-uAJTatwKAqGEDRl8SrjBMCTSIC79QJpKDuDBZ9JUzi4ENUPUlcbACdw?purpose=inline)

[Sentinex – Predictive Maintenance & Quality AI for Factories - Case Study | GroveTech | GroveTech Solutions](https://images.openai.com/static-rsc-4/v5Z2NfmPMg5m1dkWeUdTcqFcmc-u7n-WNceee-6Hwed_6LVfR3fIolwejbzTmGXTHZyvZh7Zb8gQRJCP5Of6VCZdW93zG8zrbhJUeT8KYsAYPh8RXMICSuudkPko_r9pTBtW9menCQjNeQJLe4MLiv9s8n8ws04nHijcBwal-_c?purpose=inline)

18

The dashboard should include:

**Inspection screen**

- Upload product image.
- Select product category.
- Select ResNet, ViT or DINOv2.
- Display normal/anomaly result.
- Display anomaly score.

**Visualization screen**

- Original image.
- Anomaly heatmap.
- Overlay visualization.
- Predicted defect region.

**Analytics screen**

- Total inspected images.
- Anomalies detected.
- Normal products.
- Model comparison.
- Average inference time.

**Model comparison screen**

Allow users to run the same image through all three models and compare their outputs.

This makes your research immediately demonstrable.

## **Priority 7 — Add experiment tracking and model versioning**

Good ML engineering signal

Use MLflow.

Your current notebook saves two CSV files:

```
comparison_df.to_csv(...)robustness_df.to_csv(...)
```

That's useful, but not enough for a growing ML experiment.

Track:

| Parameter         | Example          |
| ----------------- | ---------------- |
| Model             | DINOv2 ViT-S/14  |
| Category          | Bottle           |
| Input size        | 224 × 224        |
| Memory-bank size  | 42,752           |
| Sampling method   | Random / coreset |
| Distance method   | L2 / FAISS       |
| Image AUROC       | Measured result  |
| Pixel AUROC       | Measured result  |
| Inference latency | Measured result  |
| Model version     | Git commit       |

Example:

```
import mlflowwith mlflow.start_run():    mlflow.log_param("model", "dinov2")    mlflow.log_param("category", "bottle")    mlflow.log_param("image_size", 224)    mlflow.log_param("memory_bank_method", "coreset")    mlflow.log_metric(        "image_auroc",        image_auroc    )    mlflow.log_metric(        "pixel_auroc",        pixel_auroc    )
```

Also version your model artifacts and memory banks.

A deployed model should be traceable to the experiment and configuration that produced it.

## **Priority 8 — Docker, testing and CI/CD**

Must implement for software engineering credibility

This is what separates a notebook project from an engineered application.

### **Suggested testing**

Use `pytest`.

| Test               | What to verify                         |
| ------------------ | -------------------------------------- |
| Preprocessing      | Correct image shape and normalization  |
| Feature extraction | Expected embedding dimensions          |
| Memory bank        | Contains only normal training features |
| Nearest neighbour  | Correct distance calculation           |
| Threshold          | Validation-only threshold calculation  |
| API                | Valid image produces valid response    |
| Invalid upload     | Unsupported formats are rejected       |
| Batch prediction   | Multiple images are handled correctly  |

Add tests that verify FAISS and PyTorch nearest-neighbour results agree on a small fixture, allowing for floating-point tolerance.

### **Docker setup**

Create:

```
Dockerfile
docker-compose.yml
requirements.txt
.env.example
```

Your Docker Compose environment can run:

**Application architecture**

**Streamlit dashboard**

User interface

**FastAPI service**

Prediction endpoints and validation

**PyTorch**

Feature extraction

**FAISS**

Nearest-neighbour search

**PostgreSQL**

Inspection history

**MLflow**

Experiments

Use GitHub Actions to run:

```
ruff check .
pytest -q
```

on every pull request.

You do not need Kubernetes or an expensive cloud deployment to make this impressive. A working Docker Compose setup and a publicly accessible demo are enough to start.

# **3. Recommended repository structure**

I would move away from keeping everything in one notebook.

Use this structure:

```
IndustrialSight-AI/
│
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_feature_extraction.ipynb
│   ├── 03_model_comparison.ipynb
│   └── 04_robustness_analysis.ipynb
│
├── src/
│   ├── data/
│   │   ├── dataset.py
│   │   └── preprocessing.py
│   │
│   ├── models/
│   │   ├── resnet.py
│   │   ├── vit.py
│   │   └── dinov2.py
│   │
│   ├── anomaly/
│   │   ├── memory_bank.py
│   │   ├── coreset.py
│   │   ├── faiss_index.py
│   │   ├── scoring.py
│   │   └── heatmap.py
│   │
│   ├── evaluation/
│   │   ├── image_metrics.py
│   │   ├── pixel_metrics.py
│   │   └── robustness.py
│   │
│   └── api/
│       ├── main.py
│       ├── routes.py
│       └── schemas.py
│
├── frontend/
│   └── app.py
│
├── tests/
│   ├── test_dataset.py
│   ├── test_models.py
│   ├── test_anomaly.py
│   └── test_api.py
│
├── configs/
│   ├── resnet.yaml
│   ├── vit.yaml
│   └── dinov2.yaml
│
├── scripts/
│   ├── train_memory_bank.py
│   ├── evaluate.py
│   └── benchmark.py
│
├── artifacts/
│   └── .gitkeep
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .github/workflows/ci.yml
└── README.md
```

Do not commit the 4.91 GB dataset or large model checkpoints to GitHub. Provide dataset setup instructions and download model artifacts separately.

# **4. What will make this project stand out in 2027?**

I would prioritize these capabilities for the jobs you're targeting.

PROJECT VALUE BY ROLE

| Implementation                | AI/ML Engineer | Backend/SWE |
| ----------------------------- | -------------- | ----------- |
| All 15 categories             | Very high      | Medium      |
| Pixel-level evaluation        | Very high      | Low         |
| FAISS + coreset               | Very high      | High        |
| FastAPI inference             | High           | Very high   |
| PostgreSQL inspection history | Medium         | High        |
| Docker + CI/CD                | High           | Very high   |
| MLflow                        | Very high      | Medium      |
| Streamlit dashboard           | Medium         | Medium      |

My recommendation is to build the project so you can credibly discuss both ML fundamentals and backend engineering.

# **5. Execution roadmap**

Don't attempt all eight features simultaneously. Follow this order.

## **6-week implementation roadmap**

1. **Week 1 — Refactor and establish correctness**
   - Convert notebook code into Python modules.
   - Set reproducible seeds.
   - Build configurable dataset loaders.
   - Implement all 15 categories.
   - Add proper image-level metrics.

     Deliverable: Reproducible ML pipeline
2. **Week 2 — Advanced anomaly detection**
   - Ground-truth mask evaluation.
   - Pixel AUROC and AUPRO.
   - FAISS integration.
   - Memory-bank coreset selection.

     Deliverable: Optimized anomaly detection engine
3. **Week 3 — Research and benchmarking**
   - Robustness at multiple noise levels.
   - Model comparison across categories.
   - Latency and memory benchmarks.
   - MLflow experiment tracking.

     Deliverable: Research-quality evaluation
4. **Week 4 — Backend engineering**
   - FastAPI inference service.
   - Image upload validation.
   - Batch inference.
   - Inspection history in PostgreSQL.

     Deliverable: Working AI backend
5. **Week 5 — Frontend and deployment**
   - Streamlit inspection dashboard.
   - Docker and Docker Compose.
   - API documentation.
   - Error handling and logging.

     Deliverable: End-to-end application
6. **Week 6 — Testing and portfolio**
   - Pytest and GitHub Actions.
   - Performance profiling.
   - README and architecture diagrams.
   - Demo video and screenshots.
   - Document limitations and experimental results.

     Deliverable: Recruiter-ready GitHub repository

# **6. What should you NOT implement?**

This is equally important.

Avoid adding technologies just to make the project look advanced.

| Feature                     | My recommendation                              |
| --------------------------- | ---------------------------------------------- |
| LLM chatbot                 | Not necessary                                  |
| RAG pipeline                | Not necessary                                  |
| LangChain                   | Not necessary                                  |
| Kubernetes                  | Not initially                                  |
| Kafka                       | Not necessary for this workload                |
| Microservices               | Start with a modular monolith                  |
| Custom transformer training | Not necessary                                  |
| YOLO integration            | Only if you have a specific detection use case |

Your differentiator should be efficient, explainable visual anomaly detection, not a collection of unrelated technologies.

# **7. What should your final resume project look like?**

Once you actually implement and benchmark the features, a project entry could look like this:

**IndustrialSight AI | Foundation Model-Based Industrial Anomaly Detection**

- Engineered an unsupervised industrial anomaly detection pipeline using ResNet-18, ViT-B/16 and DINOv2, leveraging patch embeddings and nearest-neighbour memory banks.
- Developed memory-efficient anomaly retrieval using FAISS and coreset selection, evaluating accuracy–latency–memory trade-offs across 15 MVTec AD categories.
- Built a FastAPI inference service with image-level classification, pixel-level anomaly localization, heatmap generation and PostgreSQL-backed inspection history.
- Implemented reproducible model evaluation, robustness testing, MLflow experiment tracking, Docker deployment and automated testing.

Only use the FAISS, 15-category, pixel-level and deployment claims after those implementations are complete. Add actual performance metrics once measured.

# **8. Three questions to decide the implementation strategy**

Since you're targeting 2027 internships and full-time opportunities, I would prioritize the implementation based on the type of roles you want.

**1. Which jobs are you primarily targeting?**

AI / ML Engineer

Backend / Software Engineer

Both AI Engineering + Backend/SWE

**2. What compute resources can you use?**

Free Google Colab / Kaggle GPU only

Local laptop CPU/GPU

Can use paid cloud GPU if necessary

**3. How much time can you invest?**

2 weeks

4 weeks

6 weeks

8–10 weeks

Create my implementation plan



### Current immediate next step

**Finish and inspect the robustness benchmark, then audit the existing feature extraction and memory-bank implementation before moving to pixel-level evaluation.**

The main goal is to turn the existing working prototype into a scientifically defensible, well-evaluated, reproducible ML portfolio project.
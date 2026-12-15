"""VisionGuard: Transformer-Based Industrial Anomaly Detection and Defect Localization."""

import os
import sys

# macOS wheels for torch and faiss-cpu each bundle libomp.dylib; prevent OpenMP fork/thread crash
if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

__version__ = "1.0.0"

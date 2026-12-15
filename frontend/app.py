"""Streamlit interactive inspection dashboard for VisionGuard."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(
    page_title="VisionGuard — Industrial Anomaly Detection",
    page_icon="🔍",
    layout="wide",
)


def api_get(path: str) -> Any:
    resp = requests.get(f"{API_BASE_URL}{path}", timeout=30)
    resp.raise_for_status()
    return resp.json()


def api_post_predict(
    file_bytes: bytes,
    filename: str,
    category: str,
    model: str,
    backend: str,
) -> dict[str, Any]:
    files = {"file": (filename, file_bytes, "image/png")}
    data = {"category": category, "model": model, "backend": backend}
    resp = requests.post(f"{API_BASE_URL}/predict", files=files, data=data, timeout=120)
    if not resp.ok:
        detail = resp.json().get("detail", resp.text) if resp.headers.get("content-type", "").startswith("application/json") else resp.text
        raise RuntimeError(f"API error ({resp.status_code}): {detail}")
    return resp.json()


def fetch_artifact_bytes(relative_url: str) -> bytes:
    resp = requests.get(f"{API_BASE_URL}{relative_url}", timeout=30)
    resp.raise_for_status()
    return resp.content


st.title("VisionGuard — Industrial Visual Anomaly Detection")
st.caption("Normal-only PatchCore-style inspection powered by ResNet-18, ViT-B/16, DINOv2 ViT-S/14 & FAISS")

with st.sidebar:
    st.header("Service Status")
    try:
        health = api_get("/health")
        st.success(f"Backend: Online ({health['device']})")
        models_meta = api_get("/models")
        categories = models_meta.get("supported_categories", ["bottle"])
        backends = models_meta.get("supported_backends", ["faiss_flat"])
        model_names = [m["name"] for m in models_meta.get("models", [])] or [
            "resnet18",
            "vit_b16",
            "dinov2_vits14",
        ]
        avail_banks = health.get("available_memory_banks", {})
        st.json(avail_banks)
    except Exception as exc:
        st.error(f"FastAPI backend unreachable at {API_BASE_URL}: {exc}")
        categories = ["bottle"]
        backends = ["faiss_flat", "torch"]
        model_names = ["resnet18", "vit_b16", "dinov2_vits14"]

tab_inspect, tab_visual, tab_analytics, tab_compare = st.tabs(
    ["Inspection", "Visualization", "Analytics", "Model Comparison"]
)

with tab_inspect:
    st.subheader("Single Product Inspection")
    col1, col2, col3 = st.columns(3)
    with col1:
        selected_category = st.selectbox("Product Category", categories, index=0)
    with col2:
        selected_model = st.selectbox("Feature Extractor", model_names, index=0)
    with col3:
        selected_backend = st.selectbox("Nearest-Neighbor Backend", backends, index=0)

    uploaded = st.file_uploader(
        "Upload a product image (PNG, JPG, BMP, WEBP)",
        type=["png", "jpg", "jpeg", "bmp", "webp"],
        key="inspect_upload",
    )

    if uploaded is not None and st.button("Run Inspection", type="primary"):
        with st.spinner("Extracting spatial patches and querying memory bank..."):
            try:
                result = api_post_predict(
                    uploaded.getvalue(),
                    uploaded.name,
                    selected_category,
                    selected_model,
                    selected_backend,
                )
                st.session_state["last_inspection"] = result

                m1, m2, m3, m4 = st.columns(4)
                verdict = result["prediction"].upper()
                m1.metric("Prediction", verdict)
                m2.metric("Anomaly Score", f"{result['anomaly_score']:.4f}")
                m3.metric("Threshold (Val 95th)", f"{result['threshold']:.4f}")
                m4.metric("Latency", f"{result['processing_time_ms']:.1f} ms")

                if result["prediction"] == "anomaly":
                    st.error(f"Defect detected in `{result['category']}` (Inspection `{result['inspection_id']}`).")
                else:
                    st.success(f"Product `{result['category']}` appears normal (Inspection `{result['inspection_id']}`).")
            except Exception as exc:
                st.error(str(exc))

with tab_visual:
    st.subheader("Defect Localization Breakdown")
    last = st.session_state.get("last_inspection")
    if not last:
        st.info("Run an inspection in the **Inspection** tab to view the visual breakdown.")
    else:
        st.write(
            f"**Inspection ID:** `{last['inspection_id']}` | **Model:** `{last['model']}` | "
            f"**Score:** `{last['anomaly_score']:.4f}` vs Threshold `{last['threshold']:.4f}`"
        )
        c1, c2, c3, c4 = st.columns(4)
        try:
            c1.image(fetch_artifact_bytes(last["original_url"]), caption="Original Image", use_container_width=True)
            c2.image(fetch_artifact_bytes(last["heatmap_url"]), caption="Anomaly Heatmap", use_container_width=True)
            c3.image(fetch_artifact_bytes(last["overlay_url"]), caption="Heatmap Overlay", use_container_width=True)
            c4.image(fetch_artifact_bytes(last["mask_url"]), caption="Predicted Defect Mask", use_container_width=True)
        except Exception as exc:
            st.error(f"Could not fetch artifact images: {exc}")

with tab_analytics:
    st.subheader("Inspection Analytics & History")
    if st.button("Refresh Analytics"):
        st.rerun()
    try:
        metrics = api_get("/metrics")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Inspected", metrics["total_inspections"])
        k2.metric("Anomalies Detected", metrics["anomalies_detected"])
        k3.metric("Normal Products", metrics["normal_products"])
        k4.metric("Avg Inference Time", f"{metrics['avg_processing_time_ms']:.2f} ms")

        by_model = metrics.get("by_model", {})
        if by_model:
            st.markdown("#### Per-Model Summary")
            df_models = pd.DataFrame.from_dict(by_model, orient="index").reset_index()
            df_models = df_models.rename(columns={"index": "model"})
            st.dataframe(df_models, use_container_width=True)

        history = api_get("/inspections?limit=50")
        if history:
            st.markdown("#### Recent Inspections")
            st.dataframe(pd.DataFrame(history), use_container_width=True)
    except Exception as exc:
        st.warning(f"Unable to load analytics: {exc}")

with tab_compare:
    st.subheader("Cross-Architecture Model Comparison")
    cmp_cat = st.selectbox("Category", categories, index=0, key="cmp_cat")
    cmp_backend = st.selectbox("Backend", backends, index=0, key="cmp_backend")
    cmp_file = st.file_uploader(
        "Upload image to compare across ResNet-18, ViT-B/16, and DINOv2",
        type=["png", "jpg", "jpeg", "bmp", "webp"],
        key="cmp_upload",
    )

    if cmp_file is not None and st.button("Compare All Models", type="primary"):
        payload = cmp_file.getvalue()
        rows = []
        cols = st.columns(len(model_names))
        for idx, m_name in enumerate(model_names):
            with cols[idx]:
                st.markdown(f"**{m_name}**")
                try:
                    res = api_post_predict(payload, cmp_file.name, cmp_cat, m_name, cmp_backend)
                    st.image(
                        fetch_artifact_bytes(res["overlay_url"]),
                        caption=f"{res['prediction'].upper()} ({res['anomaly_score']:.4f})",
                        use_container_width=True,
                    )
                    rows.append(
                        {
                            "model": m_name,
                            "prediction": res["prediction"],
                            "anomaly_score": res["anomaly_score"],
                            "threshold": res["threshold"],
                            "latency_ms": res["processing_time_ms"],
                        }
                    )
                except Exception as exc:
                    st.warning(f"Unavailable: {exc}")
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

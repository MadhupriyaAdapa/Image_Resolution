"""Enhancement of Low-Resolution Images Using Deep Learning.

A clean, modern, CPU-friendly Streamlit web application that performs 4x
single-image super-resolution and optional HD face restoration using:
- Real-ESRGAN x4plus + GFPGAN v1.4 + YuNet (two-stage pipeline)
- Real-ESRGAN ONNX models (blind real-world SR that removes blur & artifacts)
- OpenCV DNN SuperRes CNN models (LapSRN, EDSR, ESPCN, FSRCNN baselines)
"""

from __future__ import annotations

import gc
import hashlib
import html
import time
from pathlib import Path
from typing import Optional

import streamlit as st

from models import (
    MODEL_REGISTRY,
    download_model_weights,
    get_aux_path,
    is_model_downloaded,
    load_gfpgan_session,
    load_superres_model,
)
from utils import (
    MAX_FILE_SIZE_MB,
    MAX_INPUT_DIMENSION,
    MIN_INPUT_DIMENSION,
    bicubic_upscale,
    enhance_image,
    format_file_size,
    get_image_stats,
    image_to_png_bytes,
    measure_sharpness,
    restore_faces_gfpgan,
    validate_and_load_image,
)

SAMPLE_DIR = Path(__file__).resolve().parent / "sample_images"
DEFAULT_MODEL_KEY = "realesrgan_gfpgan_x4"


# ---------------------------------------------------------------------------
# Page configuration & modern serene styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Image Super-Resolution (4×)",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Apply a calm, modern teal-and-sky theme with polished UI components."""
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

            html, body, [class*="css"] {
                font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            }

            /* Soft misty background with gentle teal & sky ambient glow */
            .stApp {
                background:
                    radial-gradient(circle at 12% 4%, rgba(20, 184, 166, 0.12), transparent 34%),
                    radial-gradient(circle at 88% 10%, rgba(14, 165, 233, 0.11), transparent 36%),
                    linear-gradient(180deg, #f4f9fc 0%, #eef5f9 100%);
                color: #133144;
            }

            header[data-testid="stHeader"] {
                background: transparent;
            }

            .block-container {
                padding-top: 1.75rem;
                padding-bottom: 2.75rem;
                max-width: 1180px;
            }

            /* Clean tinted sidebar */
            section[data-testid="stSidebar"] {
                background: linear-gradient(180deg, #e8f3f6 0%, #e4eff7 100%);
                border-right: 1px solid #cde0ec;
            }

            section[data-testid="stSidebar"] .block-container {
                padding-top: 1.6rem;
                padding-left: 1.25rem;
                padding-right: 1.25rem;
            }

            .sidebar-title {
                font-size: 1.15rem;
                font-weight: 700;
                color: #0f3d4c;
                margin-bottom: 0.9rem;
                padding-bottom: 0.55rem;
                border-bottom: 1px solid #c7dce8;
                letter-spacing: -0.01em;
            }

            /* Hero header card */
            .hero-card {
                background: linear-gradient(135deg, #0f766e 0%, #0d9488 48%, #0284c7 100%);
                border-radius: 18px;
                padding: 1.9rem 2.2rem;
                margin-bottom: 1.8rem;
                box-shadow: 0 12px 30px rgba(13, 148, 136, 0.18);
                color: #ffffff;
                position: relative;
                overflow: hidden;
            }

            .hero-card::after {
                content: "";
                position: absolute;
                top: -45%;
                right: -8%;
                width: 280px;
                height: 280px;
                background: radial-gradient(circle, rgba(255, 255, 255, 0.18) 0%, transparent 70%);
                pointer-events: none;
            }

            .hero-title {
                font-size: 1.95rem;
                font-weight: 800;
                color: #ffffff;
                margin: 0;
                line-height: 1.2;
                letter-spacing: -0.02em;
            }

            .hero-subtitle {
                font-size: 0.98rem;
                color: rgba(255, 255, 255, 0.90);
                margin: 0.5rem 0 0 0;
                max-width: 680px;
                line-height: 1.5;
                font-weight: 400;
            }

            /* Section header with numbered badge */
            .section-heading {
                display: flex;
                align-items: center;
                gap: 0.65rem;
                font-size: 1.18rem;
                font-weight: 700;
                color: #103247;
                margin: 0.4rem 0 0.85rem 0;
                letter-spacing: -0.01em;
            }

            .step-badge {
                display: inline-flex;
                align-items: center;
                justify-content: center;
                width: 26px;
                height: 26px;
                border-radius: 50%;
                background: linear-gradient(135deg, #0d9488 0%, #0284c7 100%);
                color: #ffffff;
                font-size: 0.82rem;
                font-weight: 700;
                box-shadow: 0 3px 8px rgba(13, 148, 136, 0.28);
            }

            /* Styled file uploader dropzone */
            [data-testid="stFileUploader"] {
                background: rgba(255, 255, 255, 0.88);
                border: 2px dashed #82c6c0;
                border-radius: 14px;
                padding: 0.95rem 1.15rem 0.85rem 1.15rem;
                transition: border-color 0.2s ease, box-shadow 0.2s ease, background-color 0.2s ease;
                box-shadow: 0 4px 16px rgba(15, 76, 92, 0.04);
            }

            [data-testid="stFileUploader"]:hover {
                border-color: #0d9488;
                background: #ffffff;
                box-shadow: 0 8px 22px rgba(13, 148, 136, 0.10);
            }

            [data-testid="stFileUploaderDropzone"] {
                background: transparent;
                border: none;
            }

            /* Sleek metadata pill strip */
            .meta-strip {
                display: flex;
                flex-wrap: wrap;
                gap: 0.55rem;
                margin: 0.9rem 0 1.1rem 0;
                align-items: center;
            }

            .meta-chip {
                display: inline-flex;
                align-items: center;
                gap: 0.35rem;
                background: #e6f6f4;
                border: 1px solid #b5e3de;
                color: #0f5650;
                padding: 0.38rem 0.8rem;
                border-radius: 999px;
                font-size: 0.82rem;
                font-weight: 500;
                box-shadow: 0 2px 6px rgba(13, 148, 136, 0.06);
            }

            .meta-chip b {
                color: #0b413c;
                font-weight: 700;
            }

            .meta-chip-sky {
                background: #e6f3fb;
                border-color: #b7dcf2;
                color: #0c4f78;
            }

            .meta-chip-sky b {
                color: #083b5b;
            }

            /* General elevated white card */
            .soft-card {
                background: rgba(255, 255, 255, 0.94);
                border: 1px solid #d5e5f0;
                border-radius: 14px;
                padding: 1.25rem 1.45rem;
                margin-top: 0.85rem;
                margin-bottom: 1.15rem;
                box-shadow: 0 6px 22px rgba(15, 76, 92, 0.05);
            }

            .steps-grid {
                display: grid;
                grid-template-columns: repeat(3, minmax(0, 1fr));
                gap: 0.95rem;
                margin-top: 0.2rem;
            }

            .mini-step {
                background: #f4fafb;
                border: 1px solid #d4eceb;
                border-radius: 12px;
                padding: 0.95rem 1.05rem;
            }

            .mini-step-num {
                font-size: 0.72rem;
                font-weight: 700;
                letter-spacing: 0.06em;
                text-transform: uppercase;
                color: #0d9488;
                margin-bottom: 0.25rem;
            }

            .mini-step-title {
                font-size: 0.94rem;
                font-weight: 700;
                color: #103247;
                margin-bottom: 0.2rem;
            }

            .mini-step-desc {
                font-size: 0.83rem;
                color: #4f6b80;
                line-height: 1.45;
                margin: 0;
            }

            @media (max-width: 780px) {
                .steps-grid {
                    grid-template-columns: 1fr;
                }
            }

            /* KPI Metric cards */
            .metric-card {
                background: #ffffff;
                border: 1px solid #d6e6f0;
                border-top: 3px solid #0d9488;
                border-radius: 12px;
                padding: 0.9rem 1.05rem;
                box-shadow: 0 4px 14px rgba(15, 76, 92, 0.05);
                height: 100%;
            }

            .metric-card-sky {
                border-top-color: #0284c7;
            }

            .metric-label {
                font-size: 0.71rem;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: #5b788e;
                font-weight: 700;
            }

            .metric-value {
                font-size: 1.2rem;
                font-weight: 800;
                color: #0f3045;
                margin-top: 0.2rem;
                letter-spacing: -0.01em;
            }

            .metric-note {
                font-size: 0.77rem;
                color: #5b788e;
                margin-top: 0.18rem;
            }

            /* Side-by-side image panel header */
            .image-panel-title {
                font-size: 0.92rem;
                font-weight: 700;
                color: #0f3c4c;
                background: linear-gradient(90deg, #e7f6f5 0%, #eaf4fb 100%);
                border: 1px solid #cfe4ea;
                border-radius: 10px;
                padding: 0.55rem 0.9rem;
                margin-bottom: 0.65rem;
                letter-spacing: -0.01em;
            }

            /* Rounded images with subtle depth */
            [data-testid="stImage"] img {
                border-radius: 12px;
                border: 1px solid #d5e5f0;
                box-shadow: 0 6px 20px rgba(15, 76, 92, 0.07);
            }

            /* Primary action buttons (Enhance & Download) */
            .stButton > button[kind="primary"],
            .stDownloadButton > button[kind="primary"] {
                background: linear-gradient(135deg, #0d9488 0%, #0284c7 100%);
                color: #ffffff;
                border: none;
                border-radius: 11px;
                padding: 0.62rem 1.4rem;
                font-weight: 700;
                letter-spacing: 0.01em;
                box-shadow: 0 6px 18px rgba(13, 148, 136, 0.25);
                transition: transform 0.15s ease, box-shadow 0.2s ease, filter 0.2s ease;
            }

            .stButton > button[kind="primary"]:hover,
            .stDownloadButton > button[kind="primary"]:hover {
                transform: translateY(-1px);
                box-shadow: 0 9px 24px rgba(13, 148, 136, 0.34);
                filter: brightness(1.03);
            }

            .stButton > button[kind="primary"]:active,
            .stDownloadButton > button[kind="primary"]:active {
                transform: translateY(0);
            }

            /* Placeholder panel before enhancement */
            .placeholder-panel {
                background: linear-gradient(145deg, #f3fafb 0%, #edf5fb 100%);
                border: 1.5px dashed #a4cfd9;
                border-radius: 12px;
                min-height: 240px;
                display: flex;
                align-items: center;
                justify-content: center;
                text-align: center;
                padding: 1.5rem;
            }

            .placeholder-icon {
                font-size: 2rem;
                margin-bottom: 0.45rem;
            }

            .placeholder-title {
                font-weight: 700;
                font-size: 1rem;
                color: #103b4c;
                margin: 0 0 0.3rem 0;
            }

            .placeholder-text {
                color: #527086;
                font-size: 0.88rem;
                margin: 0;
                line-height: 1.45;
            }

            /* Soft mint completion banner */
            .success-banner {
                background: linear-gradient(90deg, #e4f7f2 0%, #e7f4fb 100%);
                border: 1px solid #a7dfd2;
                border-left: 4px solid #0d9488;
                border-radius: 11px;
                padding: 0.8rem 1.05rem;
                color: #0e4f47;
                font-size: 0.91rem;
                margin-top: 0.75rem;
                box-shadow: 0 3px 10px rgba(13, 148, 136, 0.06);
            }

            /* Refined expander */
            [data-testid="stExpander"] {
                background: rgba(255, 255, 255, 0.82);
                border: 1px solid #d5e5f0;
                border-radius: 12px;
                overflow: hidden;
                margin-top: 1.25rem;
            }

            /* Subtle footer */
            .footer-note {
                margin-top: 2.2rem;
                padding-top: 0.9rem;
                border-top: 1px solid #d3e4ef;
                font-size: 0.8rem;
                color: #627e93;
                text-align: center;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_cached_opencv_model(model_key: str):
    """Cache lightweight OpenCV DNN models (tiny RAM footprint)."""
    return load_superres_model(model_key)


def get_available_sample_images() -> list[Path]:
    """List valid JPG/JPEG/PNG sample images bundled in sample_images/."""
    if not SAMPLE_DIR.exists():
        return []
    supported = {".jpg", ".jpeg", ".png"}
    return sorted(
        path
        for path in SAMPLE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in supported
    )


def ensure_model_ready(model_key: str) -> bool:
    """Download model weights with a live progress bar if not cached locally."""
    if is_model_downloaded(model_key):
        return True

    config = MODEL_REGISTRY[model_key]
    progress_bar = st.progress(0.0, text=f"Preparing {config.filename}...")
    try:
        def _on_progress(fraction: float, message: str) -> None:
            progress_bar.progress(fraction, text=message)

        download_model_weights(model_key, progress_callback=_on_progress)
        progress_bar.empty()
        return True
    except Exception as exc:
        progress_bar.empty()
        st.error(str(exc))
        return False


def render_metric_card(label: str, value: str, note: str = "", accent: str = "teal") -> None:
    """Render a crisp rounded summary metric card."""
    accent_cls = " metric-card-sky" if accent == "sky" else ""
    note_html = f'<div class="metric-note">{html.escape(note)}</div>' if note else ""
    st.markdown(
        f"""
        <div class="metric-card{accent_cls}">
            <div class="metric-label">{html.escape(label)}</div>
            <div class="metric-value">{html.escape(value)}</div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_heading(step: str, title: str) -> None:
    """Render a clean numbered section title."""
    st.markdown(
        f"""
        <div class="section-heading">
            <span class="step-badge">{html.escape(step)}</span>
            <span>{html.escape(title)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    """Display the clean gradient hero header."""
    st.markdown(
        """
        <div class="hero-card">
            <h1 class="hero-title">Image Super-Resolution (4&times;)</h1>
            <p class="hero-subtitle">
                Upload a low-resolution or blurry photo and enhance it to 4&times; resolution
                with crisp edges and natural face restoration.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> tuple[str, float, bool, Optional[Path]]:
    """Build a minimal, distraction-free sidebar containing only controls."""
    with st.sidebar:
        st.markdown('<div class="sidebar-title">Settings</div>', unsafe_allow_html=True)

        model_keys = list(MODEL_REGISTRY.keys())
        default_index = model_keys.index(DEFAULT_MODEL_KEY)
        selected_model_key = st.selectbox(
            "Model",
            options=model_keys,
            index=default_index,
            format_func=lambda key: MODEL_REGISTRY[key].display_name,
        )

        config = MODEL_REGISTRY[selected_model_key]
        face_strength = 0.90
        if config.backend == "onnx_gfpgan":
            face_strength = st.slider(
                "Face Restoration Strength",
                min_value=0.50,
                max_value=1.00,
                value=0.90,
                step=0.05,
            )

        show_bicubic = st.checkbox(
            "Show bicubic comparison",
            value=False,
        )

        samples = get_available_sample_images()
        selected_sample: Optional[Path] = None
        if samples:
            st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
            sample_options = [None] + samples
            selected_sample = st.selectbox(
                "Sample Image",
                options=sample_options,
                index=0,
                format_func=lambda path: "— None (use upload) —" if path is None else path.name,
            )

    return selected_model_key, face_strength, show_bicubic, selected_sample


def render_model_comparison_expander() -> None:
    """Display a clean collapsible overview of available models."""
    with st.expander("Available Models"):
        rows = [
            {
                "Model": cfg.display_name,
                "Category": cfg.category,
                "Size": cfg.approx_size_label,
                "CPU Speed": cfg.speed_label,
                "Quality": cfg.quality_label,
            }
            for cfg in MODEL_REGISTRY.values()
        ]
        st.table(rows)


def main() -> None:
    """Run the Streamlit application."""
    inject_custom_css()
    render_header()

    selected_model_key, face_strength, show_bicubic, selected_sample = render_sidebar()
    model_config = MODEL_REGISTRY[selected_model_key]

    render_section_heading("1", "Upload Image")
    uploaded_file = st.file_uploader(
        "Choose a JPG, JPEG, or PNG image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )

    source_bytes: Optional[bytes] = None
    source_name: Optional[str] = None
    source_label: str = ""

    if uploaded_file is not None:
        source_bytes = uploaded_file.getvalue()
        source_name = uploaded_file.name
        source_label = "File"
    elif selected_sample is not None:
        try:
            source_bytes = selected_sample.read_bytes()
            source_name = selected_sample.name
            source_label = "Sample"
        except OSError as exc:
            st.error(f"Could not read sample image '{selected_sample.name}': {exc}")
            return

    if source_bytes is None or source_name is None:
        st.markdown(
            """
            <div class="soft-card">
                <div class="steps-grid">
                    <div class="mini-step">
                        <div class="mini-step-num">Step 1</div>
                        <div class="mini-step-title">Upload a photo</div>
                        <p class="mini-step-desc">Drop a JPG, JPEG, or PNG image above, or pick a sample from the sidebar.</p>
                    </div>
                    <div class="mini-step">
                        <div class="mini-step-num">Step 2</div>
                        <div class="mini-step-title">Enhance by 4&times;</div>
                        <p class="mini-step-desc">Click Enhance to upscale and restore sharp edges and facial details.</p>
                    </div>
                    <div class="mini-step">
                        <div class="mini-step-num">Step 3</div>
                        <div class="mini-step-title">Compare &amp; download</div>
                        <p class="mini-step-desc">Inspect the side-by-side result and save the high-resolution PNG.</p>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_model_comparison_expander()
        st.markdown(
            '<div class="footer-note">Image Super-Resolution &middot; Real-ESRGAN &amp; GFPGAN v1.4</div>',
            unsafe_allow_html=True,
        )
        return

    try:
        original_image = validate_and_load_image(
            source_bytes,
            source_name,
            max_file_size_bytes=MAX_FILE_SIZE_MB * 1024 * 1024,
            min_dim=MIN_INPUT_DIMENSION,
            max_dim=MAX_INPUT_DIMENSION,
            auto_resize=True,
        )
    except ValueError as exc:
        st.error(f"Could not load image: {exc}")
        return

    orig_stats = get_image_stats(original_image)
    input_size_str = format_file_size(len(source_bytes))
    expected_w = orig_stats["width"] * model_config.scale
    expected_h = orig_stats["height"] * model_config.scale

    image_hash = hashlib.sha256(source_bytes).hexdigest()[:16]
    strength_tag = f":{face_strength:.2f}" if model_config.backend == "onnx_gfpgan" else ""
    run_key = f"{image_hash}:{selected_model_key}{strength_tag}"

    # Release stale high-res image buffers immediately when user changes input/model
    prev_stored = st.session_state.get("last_result")
    if prev_stored is not None and prev_stored.get("run_key") != run_key:
        st.session_state.pop("last_result", None)
        del prev_stored
        gc.collect()

    safe_name = html.escape(source_name)
    safe_model = html.escape(model_config.display_name)
    st.markdown(
        f"""
        <div class="meta-strip">
            <span class="meta-chip"><b>{html.escape(source_label)}:</b> {safe_name}</span>
            <span class="meta-chip"><b>Input:</b> {orig_stats['dimensions_label']} ({orig_stats['mode']} &middot; {input_size_str})</span>
            <span class="meta-chip meta-chip-sky"><b>Target 4&times;:</b> {expected_w} &times; {expected_h} px</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_btn, _ = st.columns([1.4, 3.6])
    with col_btn:
        enhance_clicked = st.button(
            "Enhance Image (4×)",
            type="primary",
            width="stretch",
        )

    if enhance_clicked:
        if ensure_model_ready(selected_model_key):
            inf_progress = None
            try:
                is_onnx = model_config.backend in ("onnx", "onnx_gfpgan")
                if is_onnx:
                    inf_progress = st.progress(0.0, text=f"Loading {model_config.filename}...")

                with st.spinner(
                    f"Enhancing image (4×) with {model_config.display_name}..."
                ):
                    def _on_infer_progress(fraction: float, message: str) -> None:
                        if inf_progress is not None:
                            scaled_f = (
                                fraction * 0.72
                                if model_config.backend == "onnx_gfpgan" and fraction <= 1.0
                                else fraction
                            )
                            inf_progress.progress(min(scaled_f, 1.0), text=message)

                    if is_onnx:
                        loaded_model = load_superres_model(selected_model_key)
                    else:
                        loaded_model = get_cached_opencv_model(selected_model_key)

                    sr_backend = "onnx" if is_onnx else "opencv_dnn"
                    try:
                        enhanced_image, sr_seconds = enhance_image(
                            original_image,
                            loaded_model,
                            scale=model_config.scale,
                            backend=sr_backend,
                            progress_callback=_on_infer_progress if inf_progress is not None else None,
                        )
                    finally:
                        if is_onnx:
                            del loaded_model
                            gc.collect()

                    faces_restored = 0
                    gfp_seconds = 0.0
                    if model_config.backend == "onnx_gfpgan":
                        t_gfp = time.perf_counter()

                        def _on_face_progress(fraction: float, message: str) -> None:
                            if inf_progress is not None:
                                inf_progress.progress(min(fraction, 1.0), text=message)

                        enhanced_image, faces_restored = restore_faces_gfpgan(
                            enhanced_image,
                            get_aux_path("yunet"),
                            gfpgan_session=None,
                            gfpgan_loader=load_gfpgan_session,
                            strength=face_strength,
                            progress_callback=_on_face_progress,
                        )
                        gfp_seconds = time.perf_counter() - t_gfp

                    total_seconds = sr_seconds + gfp_seconds
                    bicubic_baseline = bicubic_upscale(original_image, scale=model_config.scale)
                    baseline_sharpness = measure_sharpness(bicubic_baseline)
                    del bicubic_baseline
                    enhanced_sharpness = measure_sharpness(enhanced_image)
                    png_bytes = image_to_png_bytes(enhanced_image)
                    gc.collect()

                if inf_progress is not None:
                    inf_progress.empty()

                st.session_state["last_result"] = {
                    "run_key": run_key,
                    "source_name": source_name,
                    "model_name": model_config.display_name,
                    "model_key": selected_model_key,
                    "enhanced_image": enhanced_image,
                    "orig_stats": orig_stats,
                    "enh_stats": get_image_stats(enhanced_image),
                    "baseline_sharpness": baseline_sharpness,
                    "enhanced_sharpness": enhanced_sharpness,
                    "faces_restored": faces_restored,
                    "input_size_str": input_size_str,
                    "output_png_bytes": png_bytes,
                    "inference_seconds": total_seconds,
                }
            except Exception as exc:
                if inf_progress is not None:
                    inf_progress.empty()
                st.error(f"Enhancement failed: {exc}")
                return

    stored = st.session_state.get("last_result")
    has_current_result = stored is not None and stored.get("run_key") == run_key

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    render_section_heading("2", "Preview & Results")

    if has_current_result:
        enh_image = stored["enhanced_image"]
        enh_stats = stored["enh_stats"]
        inference_seconds = stored["inference_seconds"]
        output_png_bytes = stored["output_png_bytes"]
        output_size_str = format_file_size(len(output_png_bytes))
        base_sharp = stored["baseline_sharpness"]
        enh_sharp = stored["enhanced_sharpness"]
        sharp_ratio = (enh_sharp / base_sharp) if base_sharp > 1e-6 else 1.0
        faces_restored = stored.get("faces_restored", 0)

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_metric_card(
                "Original Size",
                orig_stats["dimensions_label"],
                f"{orig_stats['megapixels']:.2f} MP · {input_size_str}",
                accent="teal",
            )
        with m2:
            render_metric_card(
                "Enhanced Size",
                enh_stats["dimensions_label"],
                f"{enh_stats['megapixels']:.2f} MP · {output_size_str} (4×)",
                accent="sky",
            )
        with m3:
            render_metric_card(
                "Edge Sharpness",
                f"{enh_sharp:.1f} vs {base_sharp:.1f}",
                f"{sharp_ratio:.1f}× sharper than bicubic",
                accent="teal",
            )
        with m4:
            note_text = (
                f"{faces_restored} face(s) restored"
                if stored["model_key"] == "realesrgan_gfpgan_x4"
                else "CPU execution time"
            )
            render_metric_card(
                "Processing Time",
                f"{inference_seconds:.2f} s",
                note_text,
                accent="sky",
            )

        st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

        left_col, right_col = st.columns(2, gap="medium")
        with left_col:
            st.markdown(
                '<div class="image-panel-title">Original Image</div>',
                unsafe_allow_html=True,
            )
            st.image(
                original_image,
                caption=f"{orig_stats['dimensions_label']} · {orig_stats['mode']} · {input_size_str}",
                width="stretch",
            )

        with right_col:
            st.markdown(
                '<div class="image-panel-title">Enhanced Image (4×)</div>',
                unsafe_allow_html=True,
            )
            face_info = f" · {faces_restored} face(s) restored" if faces_restored > 0 else ""
            st.image(
                enh_image,
                caption=f"{enh_stats['dimensions_label']}{face_info} · PNG {output_size_str}",
                width="stretch",
            )

        if show_bicubic:
            st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
            with st.expander("Bicubic Baseline Comparison", expanded=True):
                bicubic_img = bicubic_upscale(original_image, scale=model_config.scale)
                b_col, d_col = st.columns(2, gap="medium")
                with b_col:
                    st.image(
                        bicubic_img,
                        caption=f"Bicubic ({enh_stats['dimensions_label']}) · Sharpness {base_sharp:.1f}",
                        width="stretch",
                    )
                with d_col:
                    st.image(
                        enh_image,
                        caption=f"Enhanced ({stored['model_name']}) · Sharpness {enh_sharp:.1f}",
                        width="stretch",
                    )

        st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)
        stem = Path(source_name).stem
        download_filename = f"{stem}_{selected_model_key}_enhanced.png"

        st.download_button(
            label="Download Enhanced Image (PNG)",
            data=output_png_bytes,
            file_name=download_filename,
            mime="image/png",
            type="primary",
        )
        face_msg = (
            f" and restored <b>{faces_restored} face(s)</b>"
            if faces_restored > 0
            else ""
        )
        st.markdown(
            f"""
            <div class="success-banner">
                Enhanced in <b>{inference_seconds:.2f}s</b> &mdash; upscaled from
                <b>{orig_stats['dimensions_label']}</b> to
                <b>{enh_stats['dimensions_label']}</b>{face_msg}
                ({sharp_ratio:.1f}&times; sharper edges than bicubic).
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        left_col, right_col = st.columns(2, gap="medium")
        with left_col:
            st.markdown(
                '<div class="image-panel-title">Original Image</div>',
                unsafe_allow_html=True,
            )
            st.image(
                original_image,
                caption=f"{orig_stats['dimensions_label']} · {orig_stats['mode']} · {input_size_str}",
                width="stretch",
            )
        with right_col:
            st.markdown(
                '<div class="image-panel-title">Enhanced Image (4×)</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""
                <div class="placeholder-panel">
                    <div>
                        <div class="placeholder-icon">✨</div>
                        <p class="placeholder-title">Ready to enhance</p>
                        <p class="placeholder-text">
                            Click <b>Enhance Image (4&times;)</b> above to generate a
                            <b>{expected_w} &times; {expected_h} px</b> image using
                            <b>{safe_model}</b>.
                        </p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    render_model_comparison_expander()
    st.markdown(
        '<div class="footer-note">Image Super-Resolution &middot; Real-ESRGAN &amp; GFPGAN v1.4</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

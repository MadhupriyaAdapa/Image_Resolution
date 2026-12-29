"""DeepEnhance AI — Modern 4× Image Super-Resolution Web App.

A sleek, full-width Streamlit web application with top navigation
(Home, AI Enhance, Features, Technology, About) and a royal-blue glassmorphic
interface powered by:
- Real-ESRGAN x4plus + GFPGAN v1.4 + YuNet (two-stage SR + HD face restoration)
- Real-ESRGAN ONNX models (blind real-world SR)
- OpenCV DNN SuperRes CNN baselines (LapSRN, EDSR, ESPCN, FSRCNN)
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
NAV_PAGES = ["Home", "AI Enhance", "Features", "Technology", "About"]

SHORT_MODEL_NAMES: dict[str, str] = {
    "realesrgan_gfpgan_x4": "Real-ESRGAN + GFPGAN",
    "realesrgan_x4plus": "Real-ESRGAN x4plus",
    "realesr_general_x4v3": "Real-ESRGAN v3",
    "lapsrn_x4": "LapSRN (4×)",
    "edsr_x4": "EDSR (4×)",
    "espcn_x4": "ESPCN (4×)",
    "fsrcnn_x4": "FSRCNN (4×)",
}


# ---------------------------------------------------------------------------
# Page configuration & royal-blue glassmorphic styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="DeepEnhance AI — Image Super-Resolution",
    page_icon="🪄",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def set_page(page_name: str) -> None:
    """Switch active top-navigation view."""
    if page_name in NAV_PAGES:
        st.session_state["active_page"] = page_name


def inject_custom_css(active_page: str) -> None:
    """Apply the vibrant royal-blue gradient & frosted-glass UI theme."""
    nav_slug = active_page.lower().replace(" ", "_")

    st.markdown(
        f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

            html, body, [class*="css"] {{
                font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            }}

            /* Full-bleed vibrant royal-blue gradient canvas */
            .stApp {{
                background:
                    radial-gradient(circle at 12% 8%, rgba(56, 189, 248, 0.32), transparent 38%),
                    radial-gradient(circle at 90% 92%, rgba(30, 58, 138, 0.55), transparent 44%),
                    linear-gradient(135deg, #1b9bf7 0%, #1772eb 44%, #0f44b8 80%, #0b2d82 100%);
                background-attachment: fixed;
                color: #ffffff;
            }}

            /* Hide default sidebar & Streamlit chrome for a true web-app look */
            section[data-testid="stSidebar"],
            [data-testid="stSidebarCollapsedControl"],
            [data-testid="collapsedControl"],
            header[data-testid="stHeader"] {{
                display: none !important;
            }}

            .block-container {{
                padding-top: 1.35rem !important;
                padding-bottom: 2.5rem !important;
                padding-left: 2.2rem !important;
                padding-right: 2.2rem !important;
                max-width: 1280px !important;
            }}

            /* Keep all widget labels bright & crisp on blue background */
            label, .stMarkdown p, [data-testid="stWidgetLabel"] p,
            [data-testid="stCheckbox"] label span {{
                color: rgba(255, 255, 255, 0.94) !important;
            }}

            /* ---------- Top Glass Navigation Bar ---------- */
            .st-key-top_navbar {{
                background: rgba(255, 255, 255, 0.11);
                border: 1px solid rgba(255, 255, 255, 0.28);
                backdrop-filter: blur(16px);
                -webkit-backdrop-filter: blur(16px);
                border-radius: 16px;
                padding: 0.45rem 1.25rem;
                margin-bottom: 2rem;
                box-shadow: 0 8px 30px rgba(4, 24, 78, 0.18);
            }}

            .brand-mark {{
                display: flex;
                align-items: center;
                gap: 0.55rem;
                font-size: 1.28rem;
                font-weight: 800;
                color: #ffffff;
                letter-spacing: -0.02em;
                padding: 0.25rem 0;
                white-space: nowrap;
            }}

            .st-key-top_navbar button {{
                background: transparent !important;
                border: 1px solid transparent !important;
                border-radius: 10px !important;
                color: rgba(255, 255, 255, 0.90) !important;
                font-weight: 600 !important;
                font-size: 0.92rem !important;
                padding: 0.42rem 0.65rem !important;
                min-height: 2.2rem !important;
                box-shadow: none !important;
                white-space: nowrap !important;
                transition: background 0.18s ease, color 0.18s ease, border-color 0.18s ease !important;
            }}

            .st-key-top_navbar button:hover {{
                background: rgba(255, 255, 255, 0.16) !important;
                color: #ffffff !important;
                border-color: rgba(255, 255, 255, 0.18) !important;
            }}

            .st-key-nav_{nav_slug} button {{
                background: rgba(255, 255, 255, 0.26) !important;
                border: 1px solid rgba(255, 255, 255, 0.30) !important;
                color: #ffffff !important;
                font-weight: 700 !important;
            }}

            /* ---------- Frosted Glass Cards ---------- */
            .st-key-studio_card,
            .st-key-comparison_card,
            .st-key-home_hero_card {{
                background: rgba(255, 255, 255, 0.11);
                border: 1px solid rgba(255, 255, 255, 0.28);
                backdrop-filter: blur(14px);
                -webkit-backdrop-filter: blur(14px);
                border-radius: 18px;
                padding: 1.35rem 1.45rem;
                box-shadow: 0 12px 36px rgba(5, 25, 80, 0.20);
            }}

            .glass-card {{
                background: rgba(255, 255, 255, 0.11);
                border: 1px solid rgba(255, 255, 255, 0.28);
                backdrop-filter: blur(14px);
                -webkit-backdrop-filter: blur(14px);
                border-radius: 16px;
                padding: 1.45rem 1.55rem;
                box-shadow: 0 8px 26px rgba(5, 25, 80, 0.16);
                transition: transform 0.18s ease, background 0.18s ease, border-color 0.18s ease;
                height: 100%;
            }}

            .glass-card:hover {{
                transform: translateY(-2px);
                background: rgba(255, 255, 255, 0.16);
                border-color: rgba(255, 255, 255, 0.42);
            }}

            .glass-grid-3 {{
                display: grid;
                grid-template-columns: repeat(3, minmax(0, 1fr));
                gap: 1.15rem;
                margin-top: 1.6rem;
            }}

            .glass-grid-2 {{
                display: grid;
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 1.15rem;
                margin-top: 1.5rem;
            }}

            @media (max-width: 900px) {{
                .glass-grid-3, .glass-grid-2 {{
                    grid-template-columns: 1fr;
                }}
            }}

            .card-title {{
                font-size: 1.08rem;
                font-weight: 700;
                color: #ffffff;
                margin: 0 0 0.45rem 0;
            }}

            .card-desc {{
                font-size: 0.92rem;
                color: rgba(255, 255, 255, 0.86);
                margin: 0;
                line-height: 1.5;
            }}

            /* Page Titles (centered, bold, matching screenshots) */
            .page-heading {{
                text-align: center;
                margin-top: 0.5rem;
                margin-bottom: 0.35rem;
                font-size: 2.55rem;
                font-weight: 800;
                color: #ffffff;
                letter-spacing: -0.025em;
                line-height: 1.15;
            }}

            .page-subheading {{
                text-align: center;
                font-size: 1rem;
                color: rgba(255, 255, 255, 0.88);
                margin: 0 auto 0.6rem auto;
                max-width: 640px;
                line-height: 1.5;
            }}

            /* Home hero */
            .hero-badge {{
                display: inline-block;
                background: rgba(255, 255, 255, 0.16);
                border: 1px solid rgba(255, 255, 255, 0.30);
                color: #ffffff;
                font-size: 0.8rem;
                font-weight: 700;
                letter-spacing: 0.04em;
                text-transform: uppercase;
                padding: 0.32rem 0.9rem;
                border-radius: 999px;
                margin-bottom: 1rem;
            }}

            .home-title {{
                font-size: 3rem;
                font-weight: 800;
                color: #ffffff;
                margin: 0;
                line-height: 1.12;
                letter-spacing: -0.03em;
                text-align: center;
            }}

            .home-subtitle {{
                font-size: 1.08rem;
                color: rgba(255, 255, 255, 0.90);
                margin: 0.9rem auto 1.4rem auto;
                max-width: 650px;
                text-align: center;
                line-height: 1.55;
            }}

            /* Studio Card Headers */
            .studio-header {{
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 0.75rem;
                margin-bottom: 0.85rem;
            }}

            .studio-title {{
                font-size: 1.18rem;
                font-weight: 700;
                color: #ffffff;
                margin: 0;
                display: flex;
                align-items: center;
                gap: 0.45rem;
            }}

            .status-pill {{
                display: inline-flex;
                align-items: center;
                gap: 0.35rem;
                padding: 0.28rem 0.8rem;
                border-radius: 999px;
                font-size: 0.78rem;
                font-weight: 700;
                letter-spacing: 0.01em;
                white-space: nowrap;
            }}

            .status-ready {{
                background: rgba(255, 255, 255, 0.16);
                border: 1px solid rgba(255, 255, 255, 0.32);
                color: #ffffff;
            }}

            .status-completed {{
                background: rgba(15, 118, 110, 0.82);
                border: 1px solid rgba(94, 234, 212, 0.55);
                color: #ffffff;
            }}

            /* Dashed Upload Dropzone */
            .st-key-upload_dropzone {{
                border: 1.5px dashed rgba(255, 255, 255, 0.42);
                border-radius: 14px;
                background: rgba(255, 255, 255, 0.06);
                padding: 1.15rem 1rem 0.8rem 1rem;
                text-align: center;
                margin-bottom: 0.9rem;
                transition: border-color 0.2s ease, background 0.2s ease;
            }}

            .st-key-upload_dropzone:hover {{
                border-color: rgba(255, 255, 255, 0.72);
                background: rgba(255, 255, 255, 0.11);
            }}

            .dropzone-icon {{
                font-size: 2.3rem;
                line-height: 1;
                margin-bottom: 0.35rem;
            }}

            .dropzone-title {{
                font-size: 1rem;
                font-weight: 700;
                color: #ffffff;
                margin: 0;
            }}

            .dropzone-sub {{
                font-size: 0.82rem;
                color: rgba(255, 255, 255, 0.80);
                margin: 0.18rem 0 0.55rem 0;
            }}

            .st-key-upload_dropzone [data-testid="stFileUploader"] {{
                background: rgba(255, 255, 255, 0.13);
                border: 1px solid rgba(255, 255, 255, 0.22);
                border-radius: 10px;
                padding: 0.25rem 0.55rem;
            }}

            .st-key-upload_dropzone [data-testid="stFileUploaderDropzone"] {{
                background: transparent !important;
                border: none !important;
                padding: 0.55rem 0.4rem !important;
                min-height: 0 !important;
            }}

            .st-key-upload_dropzone [data-testid="stFileUploaderDropzoneInstructions"] {{
                color: rgba(255, 255, 255, 0.88) !important;
            }}

            .st-key-upload_dropzone [data-testid="stFileUploaderDropzone"] button {{
                background: #f1f5f9 !important;
                color: #0f172a !important;
                border: none !important;
                border-radius: 7px !important;
                font-weight: 600 !important;
                padding: 0.32rem 0.85rem !important;
            }}

            /* File info strip below preview */
            .file-meta-row {{
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 0.75rem;
                font-size: 0.84rem;
                color: rgba(255, 255, 255, 0.92);
                margin: 0.55rem 0 0.7rem 0;
                padding: 0 0.15rem;
            }}

            .file-meta-name {{
                overflow: hidden;
                text-overflow: ellipsis;
                white-space: nowrap;
                font-weight: 500;
            }}

            .file-meta-size {{
                white-space: nowrap;
                font-weight: 600;
            }}

            /* Crisp White Image Frames (Before / After) */
            .st-key-orig_frame,
            .st-key-enh_frame {{
                background: #ffffff;
                border-radius: 12px;
                padding: 0.45rem;
                min-height: 215px;
                display: flex;
                align-items: center;
                justify-content: center;
                box-shadow: 0 8px 24px rgba(5, 25, 80, 0.22);
                overflow: hidden;
            }}

            .frame-label {{
                font-size: 0.88rem;
                font-weight: 700;
                color: #ffffff;
                margin-bottom: 0.45rem;
            }}

            .frame-placeholder {{
                text-align: center;
                padding: 2.2rem 1rem;
                color: #334155;
            }}

            .frame-placeholder-icon {{
                font-size: 2rem;
                margin-bottom: 0.35rem;
                opacity: 0.75;
            }}

            .frame-placeholder-title {{
                font-weight: 700;
                font-size: 0.94rem;
                color: #0f172a;
                margin: 0 0 0.2rem 0;
            }}

            .frame-placeholder-sub {{
                font-size: 0.8rem;
                color: #64748b;
                margin: 0;
            }}

            .st-key-studio_preview_img [data-testid="stImage"] img {{
                border-radius: 12px;
                box-shadow: 0 8px 22px rgba(5, 25, 80, 0.22);
            }}

            .st-key-orig_frame [data-testid="stImage"] img,
            .st-key-enh_frame [data-testid="stImage"] img {{
                border-radius: 8px;
            }}

            /* Gradient Action Buttons */
            .st-key-enhance_btn button,
            .st-key-cta_enhance button {{
                background: linear-gradient(90deg, #2563eb 0%, #0ea5e9 55%, #06b6d4 100%) !important;
                color: #ffffff !important;
                border: none !important;
                border-radius: 11px !important;
                font-weight: 700 !important;
                font-size: 0.96rem !important;
                padding: 0.68rem 1.4rem !important;
                box-shadow: 0 8px 22px rgba(6, 182, 212, 0.36) !important;
                transition: transform 0.15s ease, box-shadow 0.2s ease, filter 0.2s ease !important;
            }}

            .st-key-enhance_btn button:hover,
            .st-key-cta_enhance button:hover {{
                transform: translateY(-1px) !important;
                box-shadow: 0 11px 26px rgba(6, 182, 212, 0.48) !important;
                filter: brightness(1.04) !important;
            }}

            .st-key-cta_features button {{
                background: rgba(255, 255, 255, 0.16) !important;
                color: #ffffff !important;
                border: 1px solid rgba(255, 255, 255, 0.34) !important;
                border-radius: 11px !important;
                font-weight: 700 !important;
                font-size: 0.96rem !important;
                padding: 0.68rem 1.4rem !important;
                backdrop-filter: blur(8px) !important;
            }}

            .st-key-cta_features button:hover {{
                background: rgba(255, 255, 255, 0.24) !important;
            }}

            .st-key-download_btn button {{
                background: linear-gradient(90deg, #7c3aed 0%, #4f46e5 55%, #2563eb 100%) !important;
                color: #ffffff !important;
                border: none !important;
                border-radius: 11px !important;
                font-weight: 700 !important;
                font-size: 0.95rem !important;
                padding: 0.68rem 1.4rem !important;
                box-shadow: 0 8px 22px rgba(124, 58, 237, 0.35) !important;
                transition: transform 0.15s ease, box-shadow 0.2s ease, filter 0.2s ease !important;
            }}

            .st-key-download_btn button:hover:not(:disabled) {{
                transform: translateY(-1px) !important;
                box-shadow: 0 11px 26px rgba(124, 58, 237, 0.46) !important;
                filter: brightness(1.05) !important;
            }}

            .st-key-download_btn button:disabled {{
                opacity: 0.55 !important;
                cursor: not-allowed !important;
                box-shadow: none !important;
            }}

            /* Bottom 3 Mini Stat Pills inside Comparison Card */
            .mini-stat-row {{
                display: grid;
                grid-template-columns: repeat(3, minmax(0, 1fr));
                gap: 0.7rem;
                margin-top: 0.85rem;
            }}

            @media (max-width: 680px) {{
                .mini-stat-row {{
                    grid-template-columns: 1fr;
                }}
            }}

            .mini-stat-card {{
                background: rgba(255, 255, 255, 0.11);
                border: 1px solid rgba(255, 255, 255, 0.22);
                border-radius: 12px;
                padding: 0.72rem 0.85rem;
                display: flex;
                align-items: center;
                gap: 0.6rem;
            }}

            .mini-stat-icon {{
                font-size: 1.25rem;
                line-height: 1;
            }}

            .mini-stat-label {{
                font-size: 0.76rem;
                font-weight: 700;
                color: #ffffff;
                line-height: 1.2;
            }}

            .mini-stat-value {{
                font-size: 0.78rem;
                color: rgba(255, 255, 255, 0.84);
                margin-top: 0.1rem;
                line-height: 1.25;
            }}

            /* Glass selectbox & expander styling */
            [data-testid="stSelectbox"] > div > div {{
                background: rgba(255, 255, 255, 0.14) !important;
                border: 1px solid rgba(255, 255, 255, 0.28) !important;
                border-radius: 10px !important;
                color: #ffffff !important;
            }}

            [data-testid="stExpander"] {{
                background: rgba(255, 255, 255, 0.09) !important;
                border: 1px solid rgba(255, 255, 255, 0.24) !important;
                border-radius: 12px !important;
                margin-top: 0.65rem;
            }}

            [data-testid="stExpander"] summary p {{
                color: #ffffff !important;
                font-weight: 600 !important;
            }}

            /* Subtle footer */
            .app-footer {{
                text-align: center;
                margin-top: 2.8rem;
                padding-top: 1rem;
                border-top: 1px solid rgba(255, 255, 255, 0.16);
                font-size: 0.82rem;
                color: rgba(255, 255, 255, 0.74);
            }}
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


def render_top_navbar(active_page: str) -> None:
    """Render the frosted-glass top navigation bar."""
    with st.container(key="top_navbar"):
        brand_col, spacer_col, c1, c2, c3, c4, c5 = st.columns(
            [2.2, 1.4, 0.95, 1.35, 1.1, 1.3, 0.95],
            vertical_alignment="center",
            gap="small",
        )
        with brand_col:
            st.markdown(
                '<div class="brand-mark"><span>🪄</span><span>DeepEnhance AI</span></div>',
                unsafe_allow_html=True,
            )
        with spacer_col:
            st.write("")
        nav_cols = [c1, c2, c3, c4, c5]
        for col, page_name in zip(nav_cols, NAV_PAGES):
            slug = page_name.lower().replace(" ", "_")
            with col:
                if st.button(
                    page_name,
                    key=f"nav_{slug}",
                    width="stretch",
                ):
                    set_page(page_name)
                    st.rerun()


def render_home_page() -> None:
    """Render the welcoming Home landing page."""
    st.markdown("<div style='height:1.4rem;'></div>", unsafe_allow_html=True)
    with st.container(key="home_hero_card"):
        st.markdown(
            """
            <div style="text-align:center; padding:1.4rem 0.6rem 0.5rem 0.6rem;">
                <div class="hero-badge">✨ AI-Powered 4× Super-Resolution</div>
                <h1 class="home-title">Turn Blurry Photos Into<br>Crystal-Clear HD</h1>
                <p class="home-subtitle">
                    Restore sharp details, reduce compression noise, and enhance portraits
                    with deep learning — right from your browser in one click.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        _, b1, b2, _ = st.columns([2.2, 1.45, 1.45, 2.2], gap="medium")
        with b1:
            if st.button("🚀 Start Enhancing", key="cta_enhance", width="stretch"):
                set_page("AI Enhance")
                st.rerun()
        with b2:
            if st.button("Explore Features", key="cta_features", width="stretch"):
                set_page("Features")
                st.rerun()
        st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)

    st.markdown(
        """
        <div class="glass-grid-3">
            <div class="glass-card">
                <div class="card-title">🧠 Real-ESRGAN + GFPGAN</div>
                <p class="card-desc">Two-stage enhancement that sharpens backgrounds, hair, and textures while restoring lifelike facial details.</p>
            </div>
            <div class="glass-card">
                <div class="card-title">⚡ Seamless 4× Upscaling</div>
                <p class="card-desc">Memory-safe tiled inference handles low-res photos and large images smoothly without slowing down.</p>
            </div>
            <div class="glass-card">
                <div class="card-title">📥 Instant PNG Export</div>
                <p class="card-desc">Compare your original and enhanced images side by side and download lossless PNG results in one click.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_features_page() -> None:
    """Render the Platform Features page matching the reference layout."""
    st.markdown(
        """
        <h1 class="page-heading">Platform Features</h1>
        <p class="page-subheading">Everything included in DeepEnhance AI.</p>
        <div class="glass-grid-3">
            <div class="glass-card">
                <div class="card-title">🧠 AI Super Resolution</div>
                <p class="card-desc">Restore image clarity using deep learning.</p>
            </div>
            <div class="glass-card">
                <div class="card-title">✨ Noise Reduction</div>
                <p class="card-desc">Remove compression artifacts and grain.</p>
            </div>
            <div class="glass-card">
                <div class="card-title">🔬 4× Upscaling</div>
                <p class="card-desc">Increase image resolution while preserving detail.</p>
            </div>
            <div class="glass-card">
                <div class="card-title">⚡ Fast Processing</div>
                <p class="card-desc">Optimized tiled pipeline for smooth, reliable enhancement.</p>
            </div>
            <div class="glass-card">
                <div class="card-title">📥 One-Click Download</div>
                <p class="card-desc">Download enhanced images instantly as lossless PNG.</p>
            </div>
            <div class="glass-card">
                <div class="card-title">📱 Responsive Design</div>
                <p class="card-desc">Works beautifully on desktop and mobile screens.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_technology_page() -> None:
    """Render the Technology Stack page matching the reference layout."""
    st.markdown(
        """
        <h1 class="page-heading">Technology Stack</h1>
        <p class="page-subheading">Built with modern web and AI technologies.</p>
        <div class="glass-grid-3">
            <div class="glass-card">
                <div class="card-title">Web Interface</div>
                <p class="card-desc">Python + Streamlit</p>
            </div>
            <div class="glass-card">
                <div class="card-title">Inference Engine</div>
                <p class="card-desc">ONNX Runtime (CPU Tiled)</p>
            </div>
            <div class="glass-card">
                <div class="card-title">Language</div>
                <p class="card-desc">Python</p>
            </div>
            <div class="glass-card">
                <div class="card-title">AI Architecture</div>
                <p class="card-desc">Real-ESRGAN &amp; GFPGAN v1.4</p>
            </div>
            <div class="glass-card">
                <div class="card-title">Image Processing</div>
                <p class="card-desc">OpenCV + Pillow + NumPy</p>
            </div>
            <div class="glass-card">
                <div class="card-title">Face Detection</div>
                <p class="card-desc">YuNet 5-Point Alignment</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_about_page() -> None:
    """Render the clean About page."""
    st.markdown(
        """
        <h1 class="page-heading">About DeepEnhance AI</h1>
        <p class="page-subheading">Simple, accessible deep-learning image restoration right in your browser.</p>
        <div class="glass-grid-2">
            <div class="glass-card">
                <div class="card-title">🎯 Our Purpose</div>
                <p class="card-desc">
                    DeepEnhance AI brings state-of-the-art 4× image super-resolution and
                    portrait restoration into a clean, modern web studio. Upload any JPG,
                    JPEG, or PNG photo to sharpen details and restore clarity automatically.
                </p>
            </div>
            <div class="glass-card">
                <div class="card-title">⚙️ How It Works</div>
                <p class="card-desc">
                    Images are processed through tiled Real-ESRGAN x4plus neural networks
                    for clean, artifact-free upscaling. When portraits are detected, GFPGAN v1.4
                    refines eyes, eyebrows, lips, and skin texture for natural HD results.
                </p>
            </div>
            <div class="glass-card">
                <div class="card-title">🖼️ Multiple Model Choices</div>
                <p class="card-desc">
                    Choose Ultra HD portrait restoration, general Real-ESRGAN x4plus,
                    lightweight Real-ESRGAN v3, or classic CNN baselines (LapSRN, EDSR,
                    ESPCN, FSRCNN) directly inside the AI Enhance studio.
                </p>
            </div>
            <div class="glass-card">
                <div class="card-title">🔒 Safe &amp; Smooth Processing</div>
                <p class="card-desc">
                    Automatic smart sizing and tiled inference keep memory usage steady so
                    you can upload photos of any resolution smoothly and download lossless PNG outputs.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_enhance_page() -> None:
    """Render the two-column AI Enhancement Studio matching the reference UI."""
    # Ensure model selection & options persist cleanly across page switches
    if "selected_model_key" not in st.session_state:
        st.session_state["selected_model_key"] = DEFAULT_MODEL_KEY
    if "face_strength" not in st.session_state:
        st.session_state["face_strength"] = 0.90
    if "show_bicubic" not in st.session_state:
        st.session_state["show_bicubic"] = False

    left_col, right_col = st.columns([1.0, 1.18], gap="large", vertical_alignment="top")

    # Variables populated inside left_col and displayed in right_col
    original_image = None
    orig_stats = None
    source_bytes: Optional[bytes] = None
    source_name: Optional[str] = None
    input_size_str = ""
    expected_w = 0
    expected_h = 0
    run_key = ""
    enhance_clicked = False

    model_keys = list(MODEL_REGISTRY.keys())
    current_model_idx = model_keys.index(st.session_state["selected_model_key"])

    # ---------------- LEFT CARD: AI Enhancement Studio ----------------
    with left_col:
        with st.container(key="studio_card"):
            st.markdown(
                '<div class="studio-header">'
                '<div class="studio-title"><span>✨</span><span>AI Enhancement Studio</span></div>'
                '</div>',
                unsafe_allow_html=True,
            )

            with st.container(key="upload_dropzone"):
                st.markdown(
                    """
                    <div class="dropzone-icon">☁️</div>
                    <p class="dropzone-title">Drag &amp; Drop Your Image</p>
                    <p class="dropzone-sub">PNG · JPG · JPEG</p>
                    """,
                    unsafe_allow_html=True,
                )
                uploaded_file = st.file_uploader(
                    "Choose image",
                    type=["jpg", "jpeg", "png"],
                    label_visibility="collapsed",
                    key="studio_file_uploader",
                )

            # Resolve selected sample image if no upload is active
            selected_sample: Optional[Path] = st.session_state.get("selected_sample")

            if uploaded_file is not None:
                source_bytes = uploaded_file.getvalue()
                source_name = uploaded_file.name
            elif selected_sample is not None and isinstance(selected_sample, Path) and selected_sample.is_file():
                try:
                    source_bytes = selected_sample.read_bytes()
                    source_name = selected_sample.name
                except OSError:
                    source_bytes = None
                    source_name = None

            if source_bytes is not None and source_name is not None:
                try:
                    original_image = validate_and_load_image(
                        source_bytes,
                        source_name,
                        max_file_size_bytes=MAX_FILE_SIZE_MB * 1024 * 1024,
                        min_dim=MIN_INPUT_DIMENSION,
                        max_dim=MAX_INPUT_DIMENSION,
                        auto_resize=True,
                    )
                    orig_stats = get_image_stats(original_image)
                    input_size_str = format_file_size(len(source_bytes))
                except ValueError as exc:
                    st.error(f"Could not open this image: {exc}")
                    original_image = None

            # Preview inside left studio card
            if original_image is not None and source_name is not None:
                with st.container(key="studio_preview_img"):
                    st.image(original_image, width="stretch")
                st.markdown(
                    f"""
                    <div class="file-meta-row">
                        <span class="file-meta-name">📄 {html.escape(source_name)}</span>
                        <span class="file-meta-size">📦 {html.escape(input_size_str)}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Model selector & compact options (no left sidebar!)
            selected_model_key = st.selectbox(
                "Model",
                options=model_keys,
                index=current_model_idx,
                format_func=lambda key: MODEL_REGISTRY[key].display_name,
                key="model_selector_widget",
            )
            st.session_state["selected_model_key"] = selected_model_key
            model_config = MODEL_REGISTRY[selected_model_key]

            face_strength = float(st.session_state["face_strength"])
            if model_config.backend == "onnx_gfpgan":
                face_strength = st.slider(
                    "Face Restoration Strength",
                    min_value=0.50,
                    max_value=1.00,
                    value=face_strength,
                    step=0.05,
                    key="face_strength_widget",
                )
                st.session_state["face_strength"] = face_strength

            enhance_clicked = st.button(
                "🚀 Enhance Image",
                key="enhance_btn",
                width="stretch",
                disabled=(original_image is None),
            )

            with st.expander("More options"):
                show_bicubic = st.checkbox(
                    "Show bicubic comparison",
                    value=bool(st.session_state["show_bicubic"]),
                    key="bicubic_toggle_widget",
                )
                st.session_state["show_bicubic"] = show_bicubic

                samples = get_available_sample_images()
                if samples:
                    sample_options: list[Optional[Path]] = [None] + samples
                    cur_sample = st.session_state.get("selected_sample")
                    sample_idx = sample_options.index(cur_sample) if cur_sample in sample_options else 0
                    chosen = st.selectbox(
                        "Try a sample image",
                        options=sample_options,
                        index=sample_idx,
                        format_func=lambda p: "— None (use upload) —" if p is None else p.name,
                        key="sample_selector_widget",
                    )
                    st.session_state["selected_sample"] = chosen

    # Prepare run key & manage memory for current image/model combo
    model_config = MODEL_REGISTRY[st.session_state["selected_model_key"]]
    if original_image is not None and orig_stats is not None and source_bytes is not None:
        expected_w = orig_stats["width"] * model_config.scale
        expected_h = orig_stats["height"] * model_config.scale
        image_hash = hashlib.sha256(source_bytes).hexdigest()[:16]
        strength_tag = (
            f":{st.session_state['face_strength']:.2f}"
            if model_config.backend == "onnx_gfpgan"
            else ""
        )
        run_key = f"{image_hash}:{model_config.key}{strength_tag}"

        prev_stored = st.session_state.get("last_result")
        if prev_stored is not None and prev_stored.get("run_key") != run_key:
            st.session_state.pop("last_result", None)
            del prev_stored
            gc.collect()

    # ---------------- RIGHT CARD: Before / After Comparison ----------------
    with right_col:
        with st.container(key="comparison_card"):
            stored = st.session_state.get("last_result")
            has_current_result = bool(
                run_key and stored is not None and stored.get("run_key") == run_key
            )

            status_badge_html = (
                '<span class="status-pill status-completed">Completed</span>'
                if has_current_result
                else '<span class="status-pill status-ready">Ready</span>'
            )
            st.markdown(
                f"""
                <div class="studio-header">
                    <div class="studio-title"><span>✨</span><span>Before / After Comparison</span></div>
                    {status_badge_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Run enhancement when triggered
            if enhance_clicked and original_image is not None and orig_stats is not None:
                if ensure_model_ready(model_config.key):
                    inf_progress = None
                    try:
                        is_onnx = model_config.backend in ("onnx", "onnx_gfpgan")
                        if is_onnx:
                            inf_progress = st.progress(0.0, text=f"Loading {model_config.filename}...")

                        with st.spinner(f"Enhancing image (4×) with {SHORT_MODEL_NAMES.get(model_config.key, model_config.display_name)}..."):
                            def _on_infer_progress(fraction: float, message: str) -> None:
                                if inf_progress is not None:
                                    scaled_f = (
                                        fraction * 0.72
                                        if model_config.backend == "onnx_gfpgan" and fraction <= 1.0
                                        else fraction
                                    )
                                    inf_progress.progress(min(scaled_f, 1.0), text=message)

                            loaded_model = (
                                load_superres_model(model_config.key)
                                if is_onnx
                                else get_cached_opencv_model(model_config.key)
                            )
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
                                    strength=float(st.session_state["face_strength"]),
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
                            "model_key": model_config.key,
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
                        st.rerun()
                    except Exception as exc:
                        if inf_progress is not None:
                            inf_progress.empty()
                        st.error(f"Enhancement failed: {exc}")

            # Side-by-side white-framed image boxes
            ba_left, ba_right = st.columns(2, gap="medium")
            with ba_left:
                st.markdown('<div class="frame-label">Original</div>', unsafe_allow_html=True)
                with st.container(key="orig_frame"):
                    if original_image is not None:
                        st.image(original_image, width="stretch")
                    else:
                        st.markdown(
                            """
                            <div class="frame-placeholder">
                                <div class="frame-placeholder-icon">🖼️</div>
                                <p class="frame-placeholder-title">No image yet</p>
                                <p class="frame-placeholder-sub">Upload a photo on the left</p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

            with ba_right:
                st.markdown('<div class="frame-label">Enhanced</div>', unsafe_allow_html=True)
                with st.container(key="enh_frame"):
                    if has_current_result and stored is not None:
                        st.image(stored["enhanced_image"], width="stretch")
                    else:
                        dim_hint = (
                            f"Target: {expected_w} × {expected_h} px"
                            if expected_w and expected_h
                            else "4× HD output will appear here"
                        )
                        st.markdown(
                            f"""
                            <div class="frame-placeholder">
                                <div class="frame-placeholder-icon">✨</div>
                                <p class="frame-placeholder-title">Ready to enhance</p>
                                <p class="frame-placeholder-sub">{html.escape(dim_hint)}</p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

            st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

            # Full-width purple-to-blue Download button
            if has_current_result and stored is not None and source_name is not None:
                stem = Path(source_name).stem
                download_filename = f"{stem}_{model_config.key}_enhanced.png"
                st.download_button(
                    label="⬇ Download Enhanced Image",
                    data=stored["output_png_bytes"],
                    file_name=download_filename,
                    mime="image/png",
                    key="download_btn",
                    width="stretch",
                )
            else:
                st.button(
                    "⬇ Download Enhanced Image",
                    key="download_btn",
                    width="stretch",
                    disabled=True,
                )

            # Bottom 3 glass mini stat cards
            short_name = SHORT_MODEL_NAMES.get(model_config.key, model_config.display_name)
            if has_current_result and stored is not None:
                enh_stats = stored["enh_stats"]
                scale_val = f"4× ({enh_stats['width']}×{enh_stats['height']})"
                secs = stored["inference_seconds"]
                faces = stored.get("faces_restored", 0)
                status_val = f"Done · {secs:.1f}s" + (f" · {faces} face" + ("s" if faces != 1 else "") if faces else "")
            else:
                scale_val = "4× Upscaling"
                status_val = "Ready"

            st.markdown(
                f"""
                <div class="mini-stat-row">
                    <div class="mini-stat-card">
                        <span class="mini-stat-icon">🧠</span>
                        <div>
                            <div class="mini-stat-label">Model</div>
                            <div class="mini-stat-value">{html.escape(short_name)}</div>
                        </div>
                    </div>
                    <div class="mini-stat-card">
                        <span class="mini-stat-icon">⚡</span>
                        <div>
                            <div class="mini-stat-label">Scale</div>
                            <div class="mini-stat-value">{html.escape(scale_val)}</div>
                        </div>
                    </div>
                    <div class="mini-stat-card">
                        <span class="mini-stat-icon">✅</span>
                        <div>
                            <div class="mini-stat-label">Status</div>
                            <div class="mini-stat-value">{html.escape(status_val)}</div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Optional Bicubic baseline comparison
            if (
                has_current_result
                and stored is not None
                and original_image is not None
                and st.session_state.get("show_bicubic")
            ):
                with st.expander("Bicubic Baseline Comparison", expanded=True):
                    bicubic_img = bicubic_upscale(original_image, scale=model_config.scale)
                    bc1, bc2 = st.columns(2, gap="small")
                    with bc1:
                        st.image(
                            bicubic_img,
                            caption=f"Bicubic · Sharpness {stored['baseline_sharpness']:.1f}",
                            width="stretch",
                        )
                    with bc2:
                        st.image(
                            stored["enhanced_image"],
                            caption=f"Enhanced · Sharpness {stored['enhanced_sharpness']:.1f}",
                            width="stretch",
                        )


def main() -> None:
    """Run the DeepEnhance AI Streamlit web application."""
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Home"

    active_page = st.session_state["active_page"]
    inject_custom_css(active_page)
    render_top_navbar(active_page)

    if active_page == "Home":
        render_home_page()
    elif active_page == "AI Enhance":
        render_enhance_page()
    elif active_page == "Features":
        render_features_page()
    elif active_page == "Technology":
        render_technology_page()
    elif active_page == "About":
        render_about_page()

    st.markdown(
        '<div class="app-footer">DeepEnhance AI &middot; 4× Image Super-Resolution</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

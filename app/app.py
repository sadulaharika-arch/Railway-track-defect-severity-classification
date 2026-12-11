"""
app/app.py - Interactive Streamlit Engineering Dashboard for Indian Railways P-Way Maintenance.

Problem Statement ID: SIH-IR-TRACK-01
Predictive Track Maintenance & Defect Severity Prioritization.
Provides:
1. Real-Time Track Observation Classifier with Presets & IRPWM Safety Directives.
2. Batch Inspection CSV Upload & Maintenance Severity-Priority Dispatch Queue.
3. Model Explainability, SHAP Attributions & Publication Diagnostics.
4. System Architecture, Telemetry & Real-Time Inference Latency Benchmarking.
"""

import os
import sys
import time
import json
import tempfile
from pathlib import Path
from typing import Dict, Any, List

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import (
    SEVERITY_MAPPING,
    SEVERITY_COLORS,
    IR_ZONE_DIVISIONS,
    RAIL_SECTIONS,
    SLEEPER_TYPES,
    IR_ACTION_MAPPING,
    NUMERICAL_FEATURE_COLS,
    CATEGORICAL_FEATURE_COLS,
    TARGET_COL,
    ID_COL,
    compute_priority_score,
    categorize_priority_tier,
    generate_maintenance_dispatch_table,
)
from src.feature_engineering import DomainFeatureEngineer
from src.multimodal_processor import (
    MultimodalVideoProcessor,
    SAFETY_BASELINES,
    generate_sample_inspection_video,
)

# ---------------------------------------------------------------------------
# Streamlit Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Indian Railways Track Defect Severity Classifier",
    page_icon="🚆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Indian Railways Theme Styling
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #0b2545 0%, #134074 50%, #8da9c4 100%);
        padding: 22px 28px;
        border-radius: 10px;
        color: white;
        margin-bottom: 25px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
    .main-header h1 {
        color: #eef4f8;
        font-size: 28px;
        font-weight: 800;
        margin-bottom: 5px;
    }
    .main-header p {
        color: #dbe4ee;
        font-size: 15px;
        margin: 0;
    }
    .badge-critical {
        background-color: #dc3545;
        color: white;
        padding: 6px 14px;
        border-radius: 6px;
        font-weight: bold;
        font-size: 18px;
        display: inline-block;
    }
    .badge-high {
        background-color: #fd7e14;
        color: white;
        padding: 6px 14px;
        border-radius: 6px;
        font-weight: bold;
        font-size: 18px;
        display: inline-block;
    }
    .badge-moderate {
        background-color: #ffc107;
        color: #212529;
        padding: 6px 14px;
        border-radius: 6px;
        font-weight: bold;
        font-size: 18px;
        display: inline-block;
    }
    .badge-low {
        background-color: #28a745;
        color: white;
        padding: 6px 14px;
        border-radius: 6px;
        font-weight: bold;
        font-size: 18px;
        display: inline-block;
    }
    .action-box {
        background-color: #f8f9fa;
        border-left: 6px solid #0b2545;
        padding: 16px;
        border-radius: 4px;
        margin-top: 15px;
        font-size: 14.5px;
    }
    .metric-card {
        background-color: #ffffff;
        border-radius: 8px;
        padding: 15px;
        border: 1px solid #e0e0e0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Caching Model & Metadata
# ---------------------------------------------------------------------------
@st.cache_resource
def load_pipeline():
    model_path = PROJECT_ROOT / "models" / "champion_track_defect_pipeline.joblib"
    if not model_path.exists():
        return None
    return joblib.load(model_path)


@st.cache_data
def load_metadata():
    meta_path = PROJECT_ROOT / "models" / "model_metadata.json"
    if not meta_path.exists():
        return None
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


pipeline = load_pipeline()
metadata = load_metadata()

# Initialize Session Audit Log
if "audit_log" not in st.session_state:
    st.session_state.audit_log = []

# ---------------------------------------------------------------------------
# Header Section
# ---------------------------------------------------------------------------
st.markdown("""
<div class="main-header">
    <h1>🚆 Indian Railways — Predictive Track Defect Severity Classification</h1>
    <p>Predictive Track Maintenance & Permanent Way (P-Way) Safety Dispatch Engine</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar Configuration & Presets
# ---------------------------------------------------------------------------
st.sidebar.image(
    "https://upload.wikimedia.org/wikipedia/en/thumb/4/45/Indian_Railways_logo.svg/1200px-Indian_Railways_logo.svg.png",
    width=90,
)
st.sidebar.title("Operational Controls")

# Presets for Quick Testing
st.sidebar.subheader("Inspection Presets")
preset_choice = st.sidebar.selectbox(
    "Load Real-World Track Condition Preset:",
    [
        "Custom Configuration",
        "Normal BG Track (Routine Monitoring)",
        "Moderate Wear & Ballast Degradation (Scheduled Tamping)",
        "Excessive Gauge Spread (30 km/h Caution Order)",
        "Severe USFD Transverse Flaw (Immediate Line Block)",
    ],
)

# Set defaults based on preset
if preset_choice == "Normal BG Track (Routine Monitoring)":
    default_vals = {
        "zone": "NR-UMB", "km": 142.3, "rail": "60kg UIC", "sleeper": "PSC", "gmt": 35.0,
        "gauge": 0.4, "align": 0.8, "twist": 0.5, "uneven": 2.5, "flaw": 0.0,
        "accel": 0.12, "temp": 38.0, "rain": 5.0, "tamp": 40,
    }
elif preset_choice == "Moderate Wear & Ballast Degradation (Scheduled Tamping)":
    default_vals = {
        "zone": "SR-MAS", "km": 305.5, "rail": "60kg UIC", "sleeper": "PSC", "gmt": 58.0,
        "gauge": 6.8, "align": 5.2, "twist": 2.6, "uneven": 8.8, "flaw": 4.5,
        "accel": 0.34, "temp": 42.0, "rain": 90.0, "tamp": 210,
    }
elif preset_choice == "Excessive Gauge Spread (30 km/h Caution Order)":
    default_vals = {
        "zone": "CR-BB", "km": 78.4, "rail": "52kg", "sleeper": "PSC", "gmt": 75.0,
        "gauge": 13.5, "align": 9.2, "twist": 4.2, "uneven": 14.0, "flaw": 11.5,
        "accel": 0.56, "temp": 52.0, "rain": 40.0, "tamp": 320,
    }
elif preset_choice == "Severe USFD Transverse Flaw (Immediate Line Block)":
    default_vals = {
        "zone": "WR-BCT", "km": 412.8, "rail": "60kg UIC", "sleeper": "PSC", "gmt": 92.0,
        "gauge": 19.5, "align": 13.0, "twist": 6.5, "uneven": 20.5, "flaw": 26.0,
        "accel": 0.95, "temp": 64.0, "rain": 160.0, "tamp": 480,
    }
else:
    default_vals = {
        "zone": "SCR-SC", "km": 210.0, "rail": "60kg UIC", "sleeper": "PSC", "gmt": 45.0,
        "gauge": 3.0, "align": 2.5, "twist": 1.2, "uneven": 4.5, "flaw": 1.0,
        "accel": 0.20, "temp": 39.0, "rain": 25.0, "tamp": 90,
    }

st.sidebar.markdown("---")
# Champion Model Card
if metadata:
    st.sidebar.subheader("Champion Model Card")
    st.sidebar.info(
        f"**Architecture:** {metadata.get('champion_model_name', 'Random Forest')}\n\n"
        f"**Macro-F1 Score:** {metadata.get('metrics', {}).get('test_macro_f1', 0.96):.4f}\n\n"
        f"**Accuracy:** {metadata.get('metrics', {}).get('test_accuracy', 0.96):.4f}\n\n"
        f"**Standard:** Indian Railways P-Way Manual (2020)"
    )

# ---------------------------------------------------------------------------
# Navigation Tabs
# ---------------------------------------------------------------------------
tab_video, tab1, tab2, tab3, tab4 = st.tabs([
    "🎥 Multimodal Video & Audio Defect Inspection",
    "🔍 Manual Parameter Defect Classifier",
    "📋 Maintenance Severity-Priority Queue",
    "📊 Model Interpretability & Diagnostics",
    "⚙️ System Telemetry & Architecture",
])

# ===========================================================================
# TAB 1: Multimodal Video & Audio Defect Inspection (Primary)
# ===========================================================================
with tab_video:
    st.subheader("🎥 Multimodal Video & Synchronized Audio Defect Inspection")
    st.markdown(
        """
        Upload onboard Track Recording Car (TRC) or drone inspection video footage. 
        The system automatically extracts the visual frame sequence and the high-fidelity acoustic stream, 
        synchronizes both modalities along the spatial-temporal chainage (KM post), detects deviations 
        against **established IRPWM 2020 safety baselines**, and feeds the multimodal feature vectors into the champion defect classification pipeline.
        """
    )

    if pipeline is None:
        st.error("Champion model pipeline not found! Please run `python src/train.py` first.")
        st.stop()

    v_col1, v_col2 = st.columns([2, 1])

    with v_col1:
        uploaded_video = st.file_uploader(
            "Upload Inspection Video File (MP4, AVI, MOV, MKV):",
            type=["mp4", "avi", "mov", "mkv"],
            key="video_uploader",
        )

    with v_col2:
        st.write("Need a test video or want to load pre-calibrated footage?")
        sample_vid_path = PROJECT_ROOT / "app" / "assets" / "sample_inspection_video.mp4"
        load_sample_vid_btn = st.button("🎬 Load Pre-Calibrated Inspection Video (8s Multi-Defect)", use_container_width=True)
        if sample_vid_path.exists():
            with open(sample_vid_path, "rb") as vf:
                st.download_button(
                    label="📥 Download Test Video to Your PC (.mp4)",
                    data=vf.read(),
                    file_name="track_defect_test_video.mp4",
                    mime="video/mp4",
                    use_container_width=True,
                )
        generate_vid_btn = st.button("⚡ Re-generate Sample Multi-Defect Video", use_container_width=True)

    if generate_vid_btn:
        with st.spinner("Generating realistic 8-second Indian Railways P-Way inspection video with synchronized acoustic impact track..."):
            generate_sample_inspection_video(str(sample_vid_path), duration_sec=8)
            st.success("Generated sample video successfully!")

    # Video file path resolution
    active_video_path = None
    if uploaded_video is not None:
        temp_video_dir = tempfile.mkdtemp(prefix="user_upload_vid_")
        save_path = os.path.join(temp_video_dir, uploaded_video.name)
        with open(save_path, "wb") as f:
            f.write(uploaded_video.read())
        active_video_path = save_path
        st.session_state["active_vid_path"] = active_video_path
        st.success(f"Video uploaded: {uploaded_video.name} ({uploaded_video.size / 1024 / 1024:.2f} MB)")
    elif load_sample_vid_btn or ("active_vid_path" in st.session_state and os.path.exists(st.session_state.get("active_vid_path", ""))):
        if not sample_vid_path.exists():
            with st.spinner("Creating initial sample inspection video..."):
                generate_sample_inspection_video(str(sample_vid_path), duration_sec=8)
        active_video_path = str(sample_vid_path)
        st.session_state["active_vid_path"] = active_video_path
        st.info("Loaded pre-calibrated Indian Railways 8s inspection video (KM 142.300 - 142.478).")
    else:
        # Default to pre-calibrated sample video automatically on initial launch
        if sample_vid_path.exists():
            active_video_path = str(sample_vid_path)
            st.session_state["active_vid_path"] = active_video_path

    # Corridor Settings Expander
    with st.expander("⚙️ Inspection Speed & Operational Baseline Parameters", expanded=False):
        cfg_col1, cfg_col2, cfg_col3, cfg_col4 = st.columns(4)
        with cfg_col1:
            vid_speed = st.slider("Train Speed (km/h):", 30.0, 160.0, 80.0, 5.0)
            vid_start_km = st.number_input("Start Km Post:", value=142.3, step=0.1)
        with cfg_col2:
            vid_window_sec = st.slider("Synchronization Window (s):", 0.5, 3.0, 1.0, 0.5)
            vid_traffic = st.slider("Route Traffic Density (GMT):", 10.0, 100.0, 45.0, 5.0)
        with cfg_col3:
            vid_zone = st.selectbox("Railway Zone:", IR_ZONE_DIVISIONS, index=0, key="vid_zone_select")
            vid_rail = st.selectbox("Rail Section:", RAIL_SECTIONS, index=1, key="vid_rail_select")
        with cfg_col4:
            vid_sleeper = st.selectbox("Sleeper Structure:", SLEEPER_TYPES, index=0, key="vid_sleeper_select")
            vid_temp = st.slider("Rail Temperature (°C):", 15.0, 65.0, 38.0, 1.0, key="vid_temp_slider")

    # Process Action Button & Automatic First-Run Analysis
    if active_video_path and os.path.exists(active_video_path):
        c_play, c_action = st.columns([1, 1])
        with c_play:
            st.markdown("##### 📺 Inspection Video Stream")
            st.video(active_video_path)

        with c_action:
            st.markdown("##### 🚀 Multimodal Extraction & Baseline Defect Analysis")
            st.markdown(
                """
                Click below to trigger:
                1. **Audio Extraction:** High-fidelity 16kHz PCM audio stream separation via FFmpeg.
                2. **Visual Track Processing:** Hough edge extraction, gauge spacing & surface crack estimation via OpenCV.
                3. **Temporal Synchronization:** Windowed multimodal alignment with axle dynamic acceleration inference.
                4. **Baseline Anomaly Detection:** Real-time flagging against IRPWM 2020 safety limits.
                5. **Machine Learning Pipeline:** Multi-class classification via Champion Random Forest model.
                """
            )
            trigger_proc_btn = st.button("⚡ Run Multimodal Pipeline Analysis", type="primary", use_container_width=True)

        if trigger_proc_btn or ("multimodal_result" not in st.session_state and active_video_path and os.path.exists(active_video_path)):
            with st.spinner("Extracting audio stream, processing video frames, and synchronizing multimodal features..."):
                proc = MultimodalVideoProcessor(pipeline=pipeline, metadata=metadata)
                res = proc.process_video(
                    active_video_path,
                    window_duration_sec=vid_window_sec,
                    zone_division=vid_zone,
                    rail_section_type=vid_rail,
                    sleeper_type=vid_sleeper,
                    start_km=vid_start_km,
                    speed_kmh=vid_speed,
                    traffic_density_gmt=vid_traffic,
                    rail_temp_celsius=vid_temp,
                )
                st.session_state["multimodal_result"] = res

        # Render Results if available
        if "multimodal_result" in st.session_state:
            res = st.session_state["multimodal_result"]
            df_sync = res["telemetry_df"]
            summary = res["summary_counts"]

            st.markdown("---")
            st.markdown("### 📊 Multimodal Telemetry & Defect Classification Results")

            # KPI Metrics Row
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Windows Analyzed", f"{res['total_windows']} segments")
            m2.metric("Safety Anomaly Flags", f"{res['total_anomalies']} breaches", delta=f"{res['total_anomalies']} vs baseline", delta_color="inverse")
            m3.metric("Critical Line Blocks", f"{summary.get('Critical', 0)}", delta="Emergency" if summary.get('Critical', 0) > 0 else "Normal", delta_color="inverse")
            m4.metric("Urgent Caution Orders", f"{summary.get('High', 0)}")
            m5.metric("Peak Priority Score", f"{df_sync['priority_score'].max():.1f} / 100")

            # Interactive Plotly Multi-Trace Synchronized Timeline
            st.markdown("#### 📈 Synchronized Multimodal Telemetry Timeline (Audio, Vision, Baselines)")

            fig_multi = make_subplots(
                rows=4, cols=1,
                shared_xaxes=True,
                vertical_spacing=0.07,
                subplot_titles=(
                    "1. Visual Track Geometry vs IRPWM 2020 Baseline (Gauge Deviation & Unevenness)",
                    "2. Acoustic Stream Impact & Mechanical Vibration Shock (RMS & Crest Factor)",
                    "3. Sensor Fusion: Dynamic Axle-Box Acceleration (g) & Ultrasonic Flaw Depth (mm)",
                    "4. Predicted Defect Severity Code & P-Way Priority Score (0-100)",
                ),
                row_heights=[0.26, 0.24, 0.25, 0.25],
            )

            x_axis = df_sync["timestamp_str"]

            # Row 1: Visual Gauge Deviation & Unevenness
            fig_multi.add_trace(
                go.Scatter(x=x_axis, y=df_sync["gauge_deviation_mm"], name="Gauge Dev (mm)", line=dict(color="#0077b6", width=2.5)),
                row=1, col=1
            )
            fig_multi.add_trace(
                go.Scatter(x=x_axis, y=df_sync["unevenness_mm"], name="Unevenness (mm)", line=dict(color="#00b4d8", dash="dot", width=2)),
                row=1, col=1
            )
            # Baseline Limits
            fig_multi.add_hline(y=SAFETY_BASELINES["gauge_deviation_mm"]["normal_max"], line_dash="dash", line_color="green", annotation_text="Baseline Normal Max (3mm)", row=1, col=1)
            fig_multi.add_hline(y=SAFETY_BASELINES["gauge_deviation_mm"]["critical_threshold"], line_dash="dash", line_color="red", annotation_text="Critical Threshold (15mm)", row=1, col=1)

            # Row 2: Acoustic Stream (RMS & Crest Factor)
            fig_multi.add_trace(
                go.Scatter(x=x_axis, y=df_sync["audio_rms"], name="Audio RMS Energy", line=dict(color="#7209b7", width=2)),
                row=2, col=1
            )
            fig_multi.add_trace(
                go.Scatter(x=x_axis, y=df_sync["audio_crest_factor"] / 10.0, name="Acoustic Crest Factor (/10)", line=dict(color="#f72585", dash="dash", width=2)),
                row=2, col=1
            )
            fig_multi.add_hline(y=SAFETY_BASELINES["acoustic_rms_energy"]["normal_max"], line_dash="dot", line_color="orange", annotation_text="Acoustic Impact Baseline (0.15)", row=2, col=1)

            # Row 3: Fused Sensor Signals (Axle Accel & Flaw Depth)
            fig_multi.add_trace(
                go.Scatter(x=x_axis, y=df_sync["axle_box_accel_g"], name="Axle Accel (g)", line=dict(color="#e63946", width=2.5)),
                row=3, col=1
            )
            fig_multi.add_trace(
                go.Scatter(x=x_axis, y=df_sync["ultrasonic_flaw_depth_mm"] / 20.0, name="USFD Flaw Depth (/20mm)", line=dict(color="#d90429", dash="dot", width=2)),
                row=3, col=1
            )
            fig_multi.add_hline(y=SAFETY_BASELINES["axle_box_accel_g"]["normal_max"], line_dash="dash", line_color="green", annotation_text="Axle Accel Comfort (0.30g)", row=3, col=1)
            fig_multi.add_hline(y=SAFETY_BASELINES["axle_box_accel_g"]["critical_threshold"], line_dash="dash", line_color="red", annotation_text="Safety Emergency (0.80g)", row=3, col=1)

            # Row 4: Predicted Defect Severity & Priority Score
            sev_colors = [SEVERITY_COLORS[s] for s in df_sync["predicted_severity"]]
            fig_multi.add_trace(
                go.Scatter(
                    x=x_axis, y=df_sync["priority_score"],
                    name="Priority Score (0-100)",
                    mode="lines+markers",
                    line=dict(color="#1d3557", width=2),
                    marker=dict(size=11, color=sev_colors, line=dict(width=1.5, color="white")),
                    text=[f"{s} (Score: {sc})" for s, sc in zip(df_sync["predicted_severity"], df_sync["priority_score"])],
                ),
                row=4, col=1
            )
            fig_multi.add_hline(y=75.0, line_dash="dash", line_color="#dc3545", annotation_text="Tier-1 Immediate Block (>=75)", row=4, col=1)
            fig_multi.add_hline(y=50.0, line_dash="dash", line_color="#fd7e14", annotation_text="Tier-2 Urgent Caution (>=50)", row=4, col=1)

            fig_multi.update_layout(height=800, showlegend=True, margin=dict(l=40, r=40, t=40, b=40))
            fig_multi.update_xaxes(title_text="Inspection Timeline (mm:ss.s)", row=4, col=1)
            st.plotly_chart(fig_multi, use_container_width=True)

            # Established Baselines Reference Table
            with st.expander("📋 Established Safety Baselines Reference (Indian Railways IRPWM 2020)", expanded=False):
                baselines_records = []
                for param, data in SAFETY_BASELINES.items():
                    baselines_records.append({
                        "Parameter Metric": param.replace("_", " ").title(),
                        "Nominal Value": f"{data['nominal']} {data['unit']}",
                        "Normal Permissible Max": f"{data['normal_max']} {data['unit']}",
                        "Critical Violation Threshold": f"{data['critical_threshold']} {data['unit']}",
                        "Physical Domain Significance": data["description"],
                    })
                st.dataframe(pd.DataFrame(baselines_records), use_container_width=True)

            # Keyframes Gallery (Visual Anomaly Inspector)
            st.markdown("#### 🖼️ Synchronized Keyframe Anomaly Inspector")
            gallery = res.get("keyframes_gallery", [])
            if gallery:
                filter_choice = st.radio(
                    "Filter Inspection Keyframes:",
                    ["All Keyframes", "Anomalies Only (Baseline Breaches)", "Critical Line Blocks Only"],
                    horizontal=True,
                )

                filtered_gallery = []
                for item in gallery:
                    if filter_choice == "All Keyframes":
                        filtered_gallery.append(item)
                    elif filter_choice == "Anomalies Only (Baseline Breaches)" and item.get("is_anomaly", False):
                        filtered_gallery.append(item)
                    elif filter_choice == "Critical Line Blocks Only" and item.get("predicted_severity") == "Critical":
                        filtered_gallery.append(item)

                if filtered_gallery:
                    cols_per_row = 3
                    for i in range(0, len(filtered_gallery), cols_per_row):
                        g_cols = st.columns(cols_per_row)
                        for j in range(cols_per_row):
                            if i + j < len(filtered_gallery):
                                kf = filtered_gallery[i + j]
                                with g_cols[j]:
                                    st.image(kf["image"], use_column_width=True)
                                    sev = kf.get("predicted_severity", "Unknown")
                                    badge_class = f"badge-{sev.lower()}"
                                    st.markdown(
                                        f"<b>Time:</b> `{kf['timestamp']}` | <b>KM:</b> `{kf['km']:.3f}` | "
                                        f"<span class='{badge_class}' style='font-size:12px; padding:2px 8px;'>{sev.upper()}</span>",
                                        unsafe_allow_html=True
                                    )
                                    if kf.get("anomalies"):
                                        st.caption(f"⚠️ {kf['anomalies'][0]}")
                                    st.markdown(f"<b>Priority Score:</b> {kf.get('priority_score', 0):.1f}")
                else:
                    st.info(f"No frames match the filter '{filter_choice}'.")

            # Synchronized Telemetry Dispatch Queue (Table)
            st.markdown("#### 📋 Synchronized Multimodal Telemetry Dispatch Queue")
            display_cols = [
                "timestamp_str",
                "track_km_post",
                "gauge_deviation_mm",
                "alignment_error_mm",
                "twist_mm_per_m",
                "unevenness_mm",
                "ultrasonic_flaw_depth_mm",
                "axle_box_accel_g",
                "audio_rms",
                "audio_crest_factor",
                "predicted_severity",
                "confidence",
                "priority_score",
                "priority_tier",
                "prescribed_action",
            ]
            st.dataframe(
                df_sync[display_cols].style.apply(
                    lambda row: [f"background-color: {SEVERITY_COLORS.get(row['predicted_severity'], '#fff')}22" for _ in row],
                    axis=1
                ),
                use_container_width=True
            )

            # CSV Download
            csv_data = df_sync[display_cols].to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Multimodal Telemetry Dispatch Queue (CSV)",
                data=csv_data,
                file_name="multimodal_pway_telemetry_dispatch.csv",
                mime="text/csv",
                use_container_width=True,
            )


# ===========================================================================
# TAB 2: Manual Parameter Defect Classifier (Legacy TRC Console)
# ===========================================================================
with tab1:
    st.subheader("Field Track Recording Car (TRC) & USFD Input Console")
    st.markdown("Enter track geometry parameters and ultrasonic flaw readings to obtain immediate defect severity classification.")

    if pipeline is None:
        st.error("Champion model pipeline not found! Please run `python src/train.py` first.")
        st.stop()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("##### 📍 Track Metadata & Logistics")
        zone_div = st.selectbox("Railway Zone / Division:", IR_ZONE_DIVISIONS, index=IR_ZONE_DIVISIONS.index(default_vals["zone"]) if default_vals["zone"] in IR_ZONE_DIVISIONS else 0)
        km_post = st.number_input("Track Km Post (Chainage):", min_value=0.0, max_value=2000.0, value=float(default_vals["km"]), step=0.1)
        rail_sec = st.selectbox("Rail Section Weight:", RAIL_SECTIONS, index=RAIL_SECTIONS.index(default_vals["rail"]))
        sleeper = st.selectbox("Sleeper Type:", SLEEPER_TYPES, index=SLEEPER_TYPES.index(default_vals["sleeper"]))
        traffic_gmt = st.slider("Route Traffic Density (GMT/annum):", min_value=5.0, max_value=120.0, value=float(default_vals["gmt"]), step=1.0)

    with col2:
        st.markdown("##### 📏 Track Geometry Recording")
        gauge_dev = st.slider("Gauge Deviation from 1676mm BG (mm):", min_value=-6.0, max_value=30.0, value=float(default_vals["gauge"]), step=0.1)
        align_err = st.slider("Lateral Alignment Error (mm):", min_value=0.1, max_value=25.0, value=float(default_vals["align"]), step=0.1)
        twist = st.slider("Cross-level Twist on 3.6m base (mm/m):", min_value=0.1, max_value=10.0, value=float(default_vals["twist"]), step=0.1)
        uneven = st.slider("Longitudinal Vertical Unevenness (mm):", min_value=0.5, max_value=26.0, value=float(default_vals["uneven"]), step=0.1)

    with col3:
        st.markdown("##### 🔬 Ultrasonic & Environmental Sensors")
        flaw_depth = st.slider("USFD Ultrasonic Flaw Depth (mm):", min_value=0.0, max_value=35.0, value=float(default_vals["flaw"]), step=0.5)
        axle_acc = st.slider("Axle-Box Peak Acceleration (g):", min_value=0.04, max_value=1.50, value=float(default_vals["accel"]), step=0.01)
        rail_temp = st.slider("Rail Temperature (°C):", min_value=-5.0, max_value=72.0, value=float(default_vals["temp"]), step=0.5)
        rain_7d = st.slider("7-Day Cumulative Rainfall (mm):", min_value=0.0, max_value=350.0, value=float(default_vals["rain"]), step=5.0)
        tamp_days = st.number_input("Days Since Last Tamping Machine Pass:", min_value=1, max_value=700, value=int(default_vals["tamp"]), step=5)

    st.markdown("---")

    # Predict Button
    if st.button("🚨 Classify Track Defect & Compute P-Way Priority", type="primary", use_container_width=True):
        input_data = pd.DataFrame([{
            "zone_division": zone_div,
            "track_km_post": km_post,
            "rail_section_type": rail_sec,
            "sleeper_type": sleeper,
            "traffic_density_gmt": traffic_gmt,
            "gauge_deviation_mm": gauge_dev,
            "alignment_error_mm": align_err,
            "twist_mm_per_m": twist,
            "unevenness_mm": uneven,
            "ultrasonic_flaw_depth_mm": flaw_depth,
            "axle_box_accel_g": axle_acc,
            "rail_temp_celsius": rail_temp,
            "rainfall_7d_mm": rain_7d,
            "days_since_last_tamping": tamp_days,
        }])

        start_time = time.time()
        pred_class = int(pipeline.predict(input_data)[0])
        pred_probs = pipeline.predict_proba(input_data)[0]
        latency_ms = (time.time() - start_time) * 1000

        pred_label = SEVERITY_MAPPING[pred_class]
        confidence = float(pred_probs[pred_class])
        priority_sc = compute_priority_score(pred_class, confidence, traffic_gmt, flaw_depth)
        tier_label = categorize_priority_tier(priority_sc)
        prescribed_action = IR_ACTION_MAPPING[pred_class]

        # Log into session audit log
        st.session_state.audit_log.append({
            "timestamp": time.strftime("%H:%M:%S"),
            "km_post": km_post,
            "zone": zone_div,
            "prediction": pred_label,
            "confidence": f"{confidence*100:.1f}%",
            "priority_score": priority_sc,
            "latency_ms": f"{latency_ms:.1f}ms",
        })

        st.subheader("Classification Outcome & Operational P-Way Directive")

        badge_class = f"badge-{pred_label.lower()}"
        res_col1, res_col2, res_col3, res_col4 = st.columns([1.2, 1, 1, 1])

        with res_col1:
            st.markdown(f'<div class="{badge_class}">{pred_label.upper()} DEFECT</div>', unsafe_allow_html=True)
            st.caption(f"Inference Latency: **{latency_ms:.1f} ms**")

        with res_col2:
            st.metric("Model Confidence", f"{confidence * 100:.1f}%")

        with res_col3:
            st.metric("Maintenance Priority Score", f"{priority_sc} / 100")

        with res_col4:
            st.metric("Dispatch Urgency", tier_label.split(" (")[0])

        # Action Box
        st.markdown(f"""
        <div class="action-box">
            <b>Safety Directive (Indian Railways P-Way Manual):</b><br/>
            {prescribed_action}
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### Probability Distribution Across Severity Classes")
        prob_df = pd.DataFrame({
            "Severity Level": [SEVERITY_MAPPING[i] for i in range(4)],
            "Probability": pred_probs,
            "Color": [SEVERITY_COLORS[SEVERITY_MAPPING[i]] for i in range(4)],
        })
        fig = px.bar(
            prob_df,
            x="Severity Level",
            y="Probability",
            color="Severity Level",
            color_discrete_map=SEVERITY_COLORS,
            text=[f"{p*100:.1f}%" for p in pred_probs],
            range_y=[0.0, 1.05],
        )
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(height=320, showlegend=False, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)

        # Domain Feature Breakdown
        st.markdown("#### Domain Interaction Engineering Breakdown")
        fe_engine = DomainFeatureEngineer()
        engineered_vals = fe_engine.transform(input_data).iloc[0]

        ec1, ec2, ec3, ec4, ec5 = st.columns(5)
        with ec1:
            st.metric("Track Quality Index (TQI)", f"{engineered_vals['track_quality_index']:.2f}")
        with ec2:
            st.metric("Thermal Stress Index", f"{engineered_vals['thermal_stress_index']:.2f}")
        with ec3:
            st.metric("Structural Risk Ratio", f"{engineered_vals['structural_risk_ratio']:.2f}")
        with ec4:
            st.metric("Vibration Dynamic Load", f"{engineered_vals['vibration_dynamic_load']:.2f}")
        with ec5:
            st.metric("Ballast Degradation", f"{engineered_vals['ballast_degradation_factor']:.2f}")


# ===========================================================================
# TAB 2: Maintenance Severity-Priority Queue
# ===========================================================================
with tab2:
    st.subheader("Batch Track Inspection Logging & Priority Dispatch Generator")
    st.markdown("Upload Division TRC logs or load sample inspection records to automatically rank and export field gang dispatches.")

    up_col1, up_col2 = st.columns([2, 1])

    with up_col1:
        uploaded_file = st.file_uploader("Upload Inspection CSV File:", type=["csv"])

    with up_col2:
        st.write("Or load realistic pre-calibrated sample data:")
        load_sample_btn = st.button("📁 Load Sample Division Inspections", use_container_width=True)

    batch_df = None
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        st.success(f"Loaded {len(batch_df)} track records from uploaded file.")
    elif load_sample_btn or "batch_data" in st.session_state:
        sample_path = PROJECT_ROOT / "app" / "assets" / "sample_inspections.csv"
        if sample_path.exists():
            batch_df = pd.read_csv(sample_path)
            st.session_state["batch_data"] = batch_df
            st.info(f"Loaded {len(batch_df)} inspection observations from Indian Railways sample corridor.")
        else:
            # Load processed test set as fallback
            test_path = PROJECT_ROOT / "data" / "processed" / "test.csv"
            if test_path.exists():
                batch_df = pd.read_csv(test_path).head(30)
                st.session_state["batch_data"] = batch_df

    if batch_df is not None:
        # Run Batch Inference
        feature_cols = [c for c in batch_df.columns if c not in [TARGET_COL, "severity_name", ID_COL]]
        
        preds = pipeline.predict(batch_df[feature_cols])
        probs = pipeline.predict_proba(batch_df[feature_cols])

        dispatch_table = generate_maintenance_dispatch_table(batch_df, preds, probs)

        # High-Level Division Metrics
        crit_count = (dispatch_table["predicted_severity"] == "Critical").sum()
        high_count = (dispatch_table["predicted_severity"] == "High").sum()
        mod_count = (dispatch_table["predicted_severity"] == "Moderate").sum()
        low_count = (dispatch_table["predicted_severity"] == "Low").sum()

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Critical Line Blocks (2h)", crit_count, delta="Immediate Emergency" if crit_count > 0 else "Normal", delta_color="inverse")
        m2.metric("High Urgency (30 km/h)", high_count)
        m3.metric("Moderate Maintenance (15d)", mod_count)
        m4.metric("Normal / Routine Monitoring", low_count)

        st.markdown("---")
        # Filter controls
        fcol1, fcol2, fcol3 = st.columns(3)
        with fcol1:
            zone_filter = st.multiselect("Filter by Zone Division:", options=dispatch_table["zone_division"].unique(), default=dispatch_table["zone_division"].unique())
        with fcol2:
            severity_filter = st.multiselect("Filter by Predicted Severity:", options=["Critical", "High", "Moderate", "Low"], default=["Critical", "High", "Moderate", "Low"])
        with fcol3:
            min_score = st.slider("Minimum Priority Score:", 0.0, 100.0, 0.0)

        filtered_table = dispatch_table[
            (dispatch_table["zone_division"].isin(zone_filter)) &
            (dispatch_table["predicted_severity"].isin(severity_filter)) &
            (dispatch_table["priority_score"] >= min_score)
        ]

        st.markdown(f"##### Prioritized Maintenance Dispatch Queue ({len(filtered_table)} segments selected)")

        display_cols = [
            "dispatch_rank",
            "observation_id",
            "zone_division",
            "track_km_post",
            "predicted_severity",
            "priority_score",
            "prediction_confidence",
            "prescribed_action",
        ]
        
        # Color highlight function for dataframe
        def highlight_severity(row):
            sev = row["predicted_severity"]
            if sev == "Critical":
                return ["background-color: #f8d7da; color: #721c24; font-weight: bold;"] * len(row)
            elif sev == "High":
                return ["background-color: #ffe5d0; color: #a04000; font-weight: bold;"] * len(row)
            elif sev == "Moderate":
                return ["background-color: #fff3cd; color: #856404;"] * len(row)
            else:
                return ["background-color: #d4edda; color: #155724;"] * len(row)

        st.dataframe(
            filtered_table[display_cols].style.apply(highlight_severity, axis=1),
            use_container_width=True,
            height=380,
        )

        csv_data = filtered_table.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Prioritized P-Way Dispatch List (CSV)",
            data=csv_data,
            file_name="indian_railways_pway_maintenance_dispatch.csv",
            mime="text/csv",
            type="primary",
        )


# ===========================================================================
# TAB 3: Model Interpretability & Diagnostics
# ===========================================================================
with tab3:
    st.subheader("Model Explainability, SHAP Feature Importance & Diagnostic Validation")
    st.markdown("Academic validation artifacts and SHAP attributions explaining which sensor thresholds drive critical derailment risk.")

    if metadata and "benchmark_comparison" in metadata:
        st.markdown("##### 🏆 Multiclass Model Benchmark Comparison (5-Fold Stratified CV)")
        bench_df = pd.DataFrame(metadata["benchmark_comparison"])
        st.dataframe(
            bench_df.rename(columns={
                "model_name": "Classifier Architecture",
                "cv_macro_f1_mean": "CV Macro-F1 (Mean)",
                "cv_macro_f1_std": "CV Macro-F1 (Std)",
                "cv_weighted_f1_mean": "CV Weighted-F1",
                "cv_accuracy_mean": "CV Accuracy",
                "training_time_sec": "Train Latency (s)",
            }),
            use_container_width=True,
        )

    plots_dir = PROJECT_ROOT / "models" / "evaluation_plots"

    st.markdown("---")
    st.markdown("##### 🔬 High-Resolution Evaluation Artifacts")

    plot_tabs = st.tabs(["Confusion Diagnostics", "Per-Class F1 Metrics", "ROC & PR Curves", "SHAP Feature Attribution", "Priority Distribution"])

    with plot_tabs[0]:
        cm_path = plots_dir / "confusion_matrix.png"
        if cm_path.exists():
            st.image(str(cm_path), caption="Raw Count & Normalized Recall Confusion Matrix (Test Partition)", width="stretch")

    with plot_tabs[1]:
        pcm_path = plots_dir / "per_class_metrics.png"
        if pcm_path.exists():
            st.image(str(pcm_path), caption="Precision, Recall, and F1-Score Across Severity Levels", width="stretch")

    with plot_tabs[2]:
        roc_path = plots_dir / "roc_pr_curves.png"
        if roc_path.exists():
            st.image(str(roc_path), caption="Multiclass One-vs-Rest ROC & Precision-Recall Curves", width="stretch")

    with plot_tabs[3]:
        shap_path = plots_dir / "shap_summary.png"
        if shap_path.exists():
            st.image(str(shap_path), caption="SHAP Global Importance Explaining Critical Defect Predictions", width="stretch")
            st.markdown("""
            **Interpretability Takeaways:**
            - **Ultrasonic Flaw Depth (`ultrasonic_flaw_depth_mm`)**: Dominant driver for Critical and High severity predictions. Defect depths > 18mm trigger immediate removal.
            - **Gauge Deviation (`gauge_deviation_mm`)**: Spreading beyond +15mm shifts predictions directly into Critical due to wheel derailment hazard.
            - **Track Quality Index & Axle Acceleration**: Act as composite risk multipliers, amplifying severity on high-traffic (GMT) trunk routes.
            """)

    with plot_tabs[4]:
        pd_path = plots_dir / "priority_distribution.png"
        if pd_path.exists():
            st.image(str(pd_path), caption="Operational Maintenance Priority Score Distribution by Severity Tier", width="stretch")


# ===========================================================================
# TAB 4: System Telemetry & Architecture
# ===========================================================================
with tab4:
    st.subheader("System Telemetry, Latency Profiler & P-Way Architecture")

    # Interactive Latency Profiler
    st.markdown("##### ⏱️ Real-Time Inference Latency Profiler")
    bench_btn = st.button("Run 100-Sample Latency Profiling Benchmark")
    if bench_btn:
        test_sample = pd.DataFrame([{
            "zone_division": "NR-UMB", "track_km_post": 150.0, "rail_section_type": "60kg UIC",
            "sleeper_type": "PSC", "traffic_density_gmt": 40.0, "gauge_deviation_mm": 2.0,
            "alignment_error_mm": 1.5, "twist_mm_per_m": 0.8, "unevenness_mm": 3.5,
            "ultrasonic_flaw_depth_mm": 1.0, "axle_box_accel_g": 0.18, "rail_temp_celsius": 40.0,
            "rainfall_7d_mm": 20.0, "days_since_last_tamping": 60,
        }] * 100)

        latencies = []
        for i in range(100):
            t0 = time.perf_counter()
            _ = pipeline.predict(test_sample.iloc[[i]])
            latencies.append((time.perf_counter() - t0) * 1000)

        p50 = np.percentile(latencies, 50)
        p95 = np.percentile(latencies, 95)
        p99 = np.percentile(latencies, 99)
        avg_lat = np.mean(latencies)

        l1, l2, l3, l4 = st.columns(4)
        l1.metric("Mean Latency", f"{avg_lat:.2f} ms")
        l2.metric("Median (P50)", f"{p50:.2f} ms")
        l3.metric("P95 Latency", f"{p95:.2f} ms")
        l4.metric("Throughput", f"{1000 / avg_lat:.0f} req/s")

    st.markdown("---")
    st.markdown("##### 🏛️ Indian Railways Track Safety System Architecture")
    st.code("""
+-------------------------------------------------------------------------------------------------+
|                                INDIAN RAILWAYS FIELD INSPECTION ASSETS                          |
|                                                                                                 |
|   +-----------------------+     +--------------------------+     +--------------------------+   |
|   | Track Recording Car   |     | USFD Flaw Detection Car  |     | Axle-Box Accelerometer   |   |
|   | (Gauge, Align, Twist) |     | (Internal Rail Cracks)   |     | (Dynamic Impact Forces)  |   |
|   +-----------+-----------+     +------------+-------------+     +------------+-------------+   |
+---------------|------------------------------|--------------------------------|-----------------+
                |                              |                                |
                v                              v                                v
+-------------------------------------------------------------------------------------------------+
|                             ZERO-LEAKAGE SCIKIT-LEARN PIPELINE                                  |
|                                                                                                 |
|   1. Physics-Informed Feature Engineering (TQI, Thermal Stress, Structural Risk, Dynamic Load)  |
|   2. Preprocessing ColumnTransformer (Median SimpleImputer, RobustScaler, OneHotEncoder)        |
|   3. Champion Classifier (LightGBM / Random Forest / XGBoost with Class-Weight Calibration)     |
+-------------------------------------------------------------------------------------------------+
                                               |
                                               v
+-------------------------------------------------------------------------------------------------+
|                       INDIAN RAILWAYS PERMANENT WAY (P-WAY) DISPATCH ENGINE                     |
|                                                                                                 |
|   +----------------------------+   +----------------------------+   +------------------------+  |
|   | Priority Score Calculation |   | Operational Dispatch Tiers |   | Prescribed IRPWM Action|  |
|   | (Severity x Prob x GMT)    |   | (Tier 1 to Tier 4)         |   | (Emergency Line Block) |  |
|   +----------------------------+   +----------------------------+   +------------------------+  |
+-------------------------------------------------------------------------------------------------+
    """, language="text")

    st.markdown("---")
    st.markdown("##### 📝 Session Prediction Audit Log")
    if st.session_state.audit_log:
        audit_df = pd.DataFrame(st.session_state.audit_log)
        st.dataframe(audit_df, use_container_width=True)
    else:
        st.info("No single-observation predictions made in this session yet. Run a prediction in Tab 1 to record audit logs.")

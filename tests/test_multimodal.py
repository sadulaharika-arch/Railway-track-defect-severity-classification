"""
tests/test_multimodal.py - Unit and Integration Tests for Multimodal Video & Audio Defect Pipeline.
"""

import os
import sys
from pathlib import Path
import pytest
import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.multimodal_processor import (
    MultimodalVideoProcessor,
    SAFETY_BASELINES,
    generate_sample_inspection_video,
)


@pytest.fixture(scope="module")
def sample_video_path(tmp_path_factory):
    """Generates a short test video fixture with audio and visual defects."""
    temp_dir = tmp_path_factory.mktemp("video_test")
    vid_file = str(temp_dir / "test_track.mp4")
    generate_sample_inspection_video(vid_file, duration_sec=4, fps=20, width=640, height=360)
    return vid_file


@pytest.fixture(scope="module")
def loaded_pipeline():
    """Loads champion model pipeline."""
    model_path = PROJECT_ROOT / "models" / "champion_track_defect_pipeline.joblib"
    if model_path.exists():
        return joblib.load(model_path)
    return None


def test_safety_baselines_structure():
    """Verifies safety baselines are configured according to IRPWM 2020 standards."""
    assert "gauge_deviation_mm" in SAFETY_BASELINES
    assert "ultrasonic_flaw_depth_mm" in SAFETY_BASELINES
    assert "axle_box_accel_g" in SAFETY_BASELINES
    assert SAFETY_BASELINES["gauge_deviation_mm"]["normal_max"] == 3.0
    assert SAFETY_BASELINES["ultrasonic_flaw_depth_mm"]["normal_max"] == 4.0


def test_audio_stream_extraction(sample_video_path):
    """Verifies audio extraction returns valid non-empty audio array and sample rate."""
    processor = MultimodalVideoProcessor()
    audio, sr, duration = processor.extract_audio_stream(sample_video_path)
    assert len(audio) > 0
    assert sr == 16000
    assert duration > 0.0
    assert np.all(np.isfinite(audio))
    assert -1.5 <= np.min(audio) <= 0.0
    assert 0.0 <= np.max(audio) <= 1.5


def test_acoustic_metrics_computation():
    """Verifies acoustic features calculation."""
    processor = MultimodalVideoProcessor()
    sr = 16000
    # Clean sine wave
    t = np.linspace(0, 1.0, sr, endpoint=False)
    sine = 0.2 * np.sin(2 * np.pi * 440 * t)
    metrics = processor.compute_acoustic_window_metrics(sine, sr)

    assert "audio_rms" in metrics
    assert "audio_crest_factor" in metrics
    assert "spectral_centroid_hz" in metrics
    assert "estimated_accel_g" in metrics
    assert metrics["audio_rms"] > 0.1
    assert metrics["audio_crest_factor"] > 1.0


def test_visual_frame_metrics():
    """Verifies computer vision feature extraction on synthetic track frame."""
    processor = MultimodalVideoProcessor()
    # Create test synthetic frame
    frame = np.full((360, 640, 3), 70, dtype=np.uint8)
    metrics, annotated = processor.extract_visual_frame_metrics(frame)

    assert "gauge_deviation_mm" in metrics
    assert "alignment_error_mm" in metrics
    assert "twist_mm_per_m" in metrics
    assert "unevenness_mm" in metrics
    assert "visual_flaw_depth_mm" in metrics
    assert annotated.shape == frame.shape


def test_multimodal_end_to_end_processing(sample_video_path, loaded_pipeline):
    """Verifies full multimodal synchronization, anomaly detection and inference pipeline."""
    processor = MultimodalVideoProcessor(pipeline=loaded_pipeline)
    result = processor.process_video(sample_video_path, window_duration_sec=1.0)

    assert result["status"] == "SUCCESS"
    assert result["total_windows"] >= 3
    assert "telemetry_df" in result
    assert "summary_counts" in result
    assert "keyframes_gallery" in result

    df = result["telemetry_df"]
    assert "predicted_severity" in df.columns
    assert "priority_score" in df.columns
    assert "anomalies_count" in df.columns
    assert "gauge_deviation_mm" in df.columns
    assert "ultrasonic_flaw_depth_mm" in df.columns
    assert "axle_box_accel_g" in df.columns
    assert not df["predicted_severity"].isna().any()

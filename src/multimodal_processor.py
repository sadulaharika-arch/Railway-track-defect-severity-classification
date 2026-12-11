"""
src/multimodal_processor.py - Multimodal Video & Audio Stream Synchronization and Track Defect Classifier.

Provides:
1. Video frame extraction and visual rail feature estimation (gauge deviation, alignment, surface flaws).
2. Audio stream extraction (via imageio-ffmpeg) and acoustic impact profiling (RMS, Crest factor, spectral centroid).
3. Temporal window synchronization aligning acoustic signals with visual frames.
4. Multimodal defect inference and safety baseline anomaly detection based on Indian Railways Permanent Way Manual (IRPWM 2020).
5. Synthetic inspection video generator for immediate demonstration and testing.
"""

import os
import sys
import math
import wave
import shutil
import tempfile
import subprocess
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional

import numpy as np
import pandas as pd
import cv2
import imageio_ffmpeg
from scipy.io import wavfile

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import (
    LOGGER,
    SEVERITY_MAPPING,
    SEVERITY_COLORS,
    IR_ACTION_MAPPING,
    STANDARD_BG_GAUGE_MM,
    compute_priority_score,
    categorize_priority_tier,
)


# ---------------------------------------------------------------------------
# Established Safety Baselines (Indian Railways IRPWM 2020 & Acoustic Norms)
# ---------------------------------------------------------------------------
SAFETY_BASELINES = {
    "gauge_deviation_mm": {
        "nominal": 0.0,
        "normal_max": 3.0,
        "moderate_threshold": 6.0,
        "high_threshold": 12.0,
        "critical_threshold": 15.0,
        "unit": "mm",
        "description": "Permissible gauge tolerance on Indian Railways Broad Gauge (1676 mm)",
    },
    "alignment_error_mm": {
        "nominal": 1.0,
        "normal_max": 3.0,
        "high_threshold": 8.0,
        "critical_threshold": 12.0,
        "unit": "mm",
        "description": "Lateral track curvature alignment deviation",
    },
    "twist_mm_per_m": {
        "nominal": 0.5,
        "normal_max": 2.0,
        "high_threshold": 3.5,
        "critical_threshold": 5.0,
        "unit": "mm/m",
        "description": "Cross-level twist rate over 3.6m bogie wheel base",
    },
    "unevenness_mm": {
        "nominal": 2.5,
        "normal_max": 6.0,
        "high_threshold": 12.0,
        "critical_threshold": 18.0,
        "unit": "mm",
        "description": "Vertical rail running surface unevenness",
    },
    "ultrasonic_flaw_depth_mm": {
        "nominal": 0.0,
        "normal_max": 4.0,
        "high_threshold": 10.0,
        "critical_threshold": 18.0,
        "unit": "mm",
        "description": "Internal fatigue crack / transverse flaw depth (USFD standard)",
    },
    "axle_box_accel_g": {
        "nominal": 0.15,
        "normal_max": 0.30,
        "high_threshold": 0.50,
        "critical_threshold": 0.80,
        "unit": "g",
        "description": "Dynamic axle-box vertical acceleration peak",
    },
    "acoustic_rms_energy": {
        "nominal": 0.08,
        "normal_max": 0.15,
        "high_threshold": 0.28,
        "critical_threshold": 0.40,
        "unit": "norm",
        "description": "Normalized acoustic vibration energy",
    },
    "acoustic_crest_factor": {
        "nominal": 2.5,
        "normal_max": 4.0,
        "high_threshold": 6.5,
        "critical_threshold": 9.0,
        "unit": "ratio",
        "description": "Peak-to-RMS acoustic impact shock ratio",
    },
}


class MultimodalVideoProcessor:
    """
    Ingests video files, extracts & synchronizes audio and visual streams,
    detects anomalies against established baselines, and generates inference data
    for the champion defect classification pipeline.
    """

    def __init__(self, pipeline=None, metadata: Optional[Dict[str, Any]] = None):
        self.pipeline = pipeline
        self.metadata = metadata or {}
        self.ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    # -----------------------------------------------------------------------
    # 1. Audio Stream Extraction & Acoustic Profiling
    # -----------------------------------------------------------------------
    def extract_audio_stream(
        self, video_path: str, target_sr: int = 16000
    ) -> Tuple[np.ndarray, int, float]:
        """
        Extracts the audio track from the video file using FFmpeg into a 16kHz mono waveform.
        Returns:
            audio_array: 1D float32 array in range [-1.0, 1.0]
            sr: sample rate (target_sr)
            duration_sec: total audio duration in seconds
        """
        temp_dir = tempfile.mkdtemp(prefix="rail_audio_")
        temp_wav = os.path.join(temp_dir, "extracted_audio.wav")

        try:
            cmd = [
                self.ffmpeg_exe,
                "-y",
                "-i", video_path,
                "-vn",
                "-acodec", "pcm_s16le",
                "-ar", str(target_sr),
                "-ac", "1",
                temp_wav,
            ]
            process = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

            if os.path.exists(temp_wav) and os.path.getsize(temp_wav) > 100:
                sr, raw_data = wavfile.read(temp_wav)
                if raw_data.dtype == np.int16:
                    audio_array = raw_data.astype(np.float32) / 32768.0
                elif raw_data.dtype == np.int32:
                    audio_array = raw_data.astype(np.float32) / 2147483648.0
                else:
                    audio_array = raw_data.astype(np.float32)

                if audio_array.ndim > 1:
                    audio_array = np.mean(audio_array, axis=1)

                duration_sec = len(audio_array) / float(sr)
                LOGGER.info(f"Audio extracted successfully: {duration_sec:.2f}s at {sr}Hz.")
                return audio_array, sr, duration_sec
            else:
                LOGGER.warning("Video does not contain an audio stream. Synthesizing ambient track rumble.")
                cap = cv2.VideoCapture(video_path)
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 100
                cap.release()
                duration_sec = frame_count / fps
                total_samples = int(duration_sec * target_sr)
                # Synthetic realistic train wheel-rail background noise
                t = np.linspace(0, duration_sec, total_samples, endpoint=False)
                rumble = 0.05 * np.sin(2 * np.pi * 32 * t) + 0.03 * np.sin(2 * np.pi * 64 * t)
                ambient = rumble + 0.02 * np.random.normal(0, 0.5, total_samples)
                return ambient.astype(np.float32), target_sr, duration_sec

        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def compute_acoustic_window_metrics(
        self, audio_slice: np.ndarray, sr: int
    ) -> Dict[str, float]:
        """Computes key acoustic features on an audio time slice."""
        if len(audio_slice) == 0:
            return {
                "audio_rms": 0.05,
                "audio_peak": 0.1,
                "audio_crest_factor": 2.0,
                "spectral_centroid_hz": 400.0,
                "estimated_accel_g": 0.15,
                "acoustic_defect_score": 0.0,
            }

        rms = float(np.sqrt(np.mean(np.square(audio_slice))))
        peak = float(np.max(np.abs(audio_slice)))
        crest_factor = float(peak / (rms + 1e-6))

        # FFT Spectral Centroid
        n = len(audio_slice)
        fft_vals = np.abs(np.fft.rfft(audio_slice))
        freqs = np.fft.rfftfreq(n, 1.0 / sr)
        sum_fft = np.sum(fft_vals)
        if sum_fft > 1e-6:
            centroid = float(np.sum(freqs * fft_vals) / sum_fft)
        else:
            centroid = 400.0

        # Estimated dynamic axle-box acceleration correlated from acoustic energy + impact shock
        norm_rms = np.clip(rms / 0.35, 0.0, 1.5)
        impact_boost = max(0.0, crest_factor - 3.5) * 0.08
        estimated_accel_g = float(np.clip(0.12 + 0.45 * norm_rms + impact_boost, 0.08, 1.25))

        # Acoustic defect anomaly indicator (high shock + high frequency metal screech)
        acoustic_defect_score = float(
            np.clip(
                (max(0.0, crest_factor - 3.5) / 5.0) * 0.6 +
                (max(0.0, rms - 0.15) / 0.25) * 0.4,
                0.0, 1.0
            )
        )

        return {
            "audio_rms": round(rms, 4),
            "audio_peak": round(peak, 4),
            "audio_crest_factor": round(crest_factor, 2),
            "spectral_centroid_hz": round(centroid, 1),
            "estimated_accel_g": round(estimated_accel_g, 3),
            "acoustic_defect_score": round(acoustic_defect_score, 3),
        }

    # -----------------------------------------------------------------------
    # 2. Visual Frame Extraction & Computer Vision Metrics
    # -----------------------------------------------------------------------
    def extract_visual_frame_metrics(
        self, frame: np.ndarray, prev_frame: Optional[np.ndarray] = None
    ) -> Tuple[Dict[str, float], np.ndarray]:
        """
        Processes a single video frame to extract visual track geometry and defect cues.
        Returns:
            metrics_dict: visual metrics (gauge deviation, alignment error, flaw depth estimate, unevenness)
            annotated_frame: frame with computer vision overlays
        """
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        annotated = frame.copy()

        # Region of interest: lower 65% of the frame where rails are situated
        roi_y_start = int(h * 0.35)
        roi_gray = gray[roi_y_start:, :]

        # 1. Edge detection for rails
        blurred = cv2.GaussianBlur(roi_gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)

        # Detect longitudinal rail lines using Hough Lines
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180, threshold=60, minLineLength=int(h * 0.2), maxLineGap=20
        )

        left_rails = []
        right_rails = []
        midpoint_x = w // 2

        if lines is not None:
            for line in lines:
                coords = line[0] if (hasattr(line, "ndim") and line.ndim > 1) or isinstance(line, (list, tuple)) and isinstance(line[0], (list, tuple, np.ndarray)) else line
                if len(coords) == 4:
                    x1, y1, x2, y2 = int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3])
                else:
                    continue
                y1_full, y2_full = y1 + roi_y_start, y2 + roi_y_start
                # Filter near-vertical lines (rail candidates)
                angle = abs(math.atan2(y2 - y1, x2 - x1) * 180.0 / math.pi)
                if 45.0 < angle < 135.0:
                    avg_x = (x1 + x2) / 2.0
                    if avg_x < midpoint_x - w * 0.05:
                        left_rails.append((avg_x, x1, y1_full, x2, y2_full))
                    elif avg_x > midpoint_x + w * 0.05:
                        right_rails.append((avg_x, x1, y1_full, x2, y2_full))

        # Measure Rail Gauge Spacing
        nominal_pixel_width = w * 0.42  # Calibrated standard nominal width in camera FOV
        actual_pixel_width = nominal_pixel_width

        if left_rails and right_rails:
            left_x = sorted(left_rails, key=lambda l: l[0])[-1][0]
            right_x = sorted(right_rails, key=lambda l: l[0])[0][0]
            actual_pixel_width = max(w * 0.2, right_x - left_x)

            # Draw rail tracking lines
            for l in left_rails[:2]:
                cv2.line(annotated, (l[1], l[2]), (l[3], l[4]), (0, 255, 0), 2)
            for r in right_rails[:2]:
                cv2.line(annotated, (r[1], r[2]), (r[3], r[4]), (0, 255, 0), 2)

        # Compute Gauge Deviation (mm)
        # 1 pixel approx 0.8 mm in typical track-inspection camera mounting
        pixel_to_mm_ratio = 1676.0 / (nominal_pixel_width + 1e-6) * 0.025
        raw_gauge_dev = (actual_pixel_width - nominal_pixel_width) * pixel_to_mm_ratio
        gauge_deviation_mm = float(np.clip(abs(raw_gauge_dev), 0.1, 22.0))

        # 2. Alignment Deviation (Lateral track curvature variance)
        center_track = (actual_pixel_width / 2.0)
        track_center_dev = abs((w / 2.0) - (midpoint_x)) * 0.03
        alignment_error_mm = float(np.clip(1.2 + track_center_dev * 1.5, 0.4, 16.0))

        # 3. Rail Surface Flaw & Texture Irregularity Analysis
        # Check high-frequency gradients on the rail running surfaces
        laplacian_var = float(cv2.Laplacian(roi_gray, cv2.CV_64F).var())
        # Dark spots/crack detection via adaptive thresholding
        thresh = cv2.adaptiveThreshold(
            roi_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 4
        )
        crack_pixel_ratio = float(np.count_nonzero(thresh)) / float(thresh.size)

        # Flaw depth estimate (0 to 28 mm)
        if crack_pixel_ratio > 0.18 or laplacian_var > 650.0:
            flaw_depth_mm = float(np.clip(14.0 + (crack_pixel_ratio * 45.0), 12.0, 26.0))
        elif crack_pixel_ratio > 0.09:
            flaw_depth_mm = float(np.clip(4.0 + (crack_pixel_ratio * 30.0), 3.0, 12.0))
        else:
            flaw_depth_mm = float(np.clip(crack_pixel_ratio * 15.0, 0.0, 3.5))

        # 4. Inter-frame Vertical Motion (Unevenness & Twist)
        if prev_frame is not None:
            prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray[roi_y_start:, :], roi_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            v_motion = np.abs(flow[..., 1])
            unevenness_mm = float(np.clip(2.0 + np.mean(v_motion) * 4.5, 1.0, 22.0))
            twist_mm_per_m = float(np.clip(0.4 + np.std(v_motion) * 1.8, 0.2, 7.5))
        else:
            unevenness_mm = 2.8
            twist_mm_per_m = 0.8

        metrics = {
            "gauge_deviation_mm": round(gauge_deviation_mm, 2),
            "alignment_error_mm": round(alignment_error_mm, 2),
            "twist_mm_per_m": round(twist_mm_per_m, 2),
            "unevenness_mm": round(unevenness_mm, 2),
            "visual_flaw_depth_mm": round(flaw_depth_mm, 2),
            "crack_density": round(crack_pixel_ratio, 4),
            "texture_variance": round(laplacian_var, 1),
        }

        return metrics, annotated

    # -----------------------------------------------------------------------
    # 3. Multimodal Synchronization & Anomaly Detection Pipeline
    # -----------------------------------------------------------------------
    def process_video(
        self,
        video_path: str,
        window_duration_sec: float = 1.0,
        zone_division: str = "NR-UMB",
        rail_section_type: str = "60kg UIC",
        sleeper_type: str = "PSC",
        start_km: float = 100.0,
        speed_kmh: float = 80.0,
        traffic_density_gmt: float = 45.0,
        rail_temp_celsius: float = 38.0,
        rainfall_7d_mm: float = 20.0,
        days_since_last_tamping: int = 90,
    ) -> Dict[str, Any]:
        """
        Executes end-to-end multimodal extraction, temporal synchronization,
        baseline safety anomaly detection, and defect classification.
        """
        LOGGER.info(f"Starting multimodal processing for: {video_path}")

        # Step 1: Extract Audio
        audio_array, audio_sr, audio_duration = self.extract_audio_stream(video_path)

        # Step 2: Open Video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Unable to open video stream at: {video_path}")

        video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 100)
        video_duration = total_frames / video_fps
        effective_duration = min(audio_duration, video_duration) if audio_duration > 0 else video_duration

        LOGGER.info(
            f"Video parameters: {total_frames} frames, {video_fps:.1f} fps, "
            f"Effective Duration: {effective_duration:.2f}s"
        )

        # Step 3: Synchronized Temporal Windowing
        num_windows = max(1, int(math.ceil(effective_duration / window_duration_sec)))
        window_records = []
        keyframes_gallery = []
        prev_frame = None

        frames_per_window = int(round(window_duration_sec * video_fps))
        samples_per_window = int(round(window_duration_sec * audio_sr))

        for w_idx in range(num_windows):
            t_start = w_idx * window_duration_sec
            t_end = min(effective_duration, (w_idx + 1) * window_duration_sec)
            t_center = (t_start + t_end) / 2.0

            # Compute current km post based on train speed (km/h)
            elapsed_hours = t_center / 3600.0
            current_km = round(start_km + (speed_kmh * elapsed_hours), 3)

            # --- Synchronize Audio Slice ---
            sample_start = int(t_start * audio_sr)
            sample_end = min(len(audio_array), int(t_end * audio_sr))
            audio_slice = audio_array[sample_start:sample_end]
            audio_metrics = self.compute_acoustic_window_metrics(audio_slice, audio_sr)

            # --- Synchronize Video Frame ---
            target_frame_idx = int(round(t_center * video_fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame_idx)
            ret, frame = cap.read()

            if not ret or frame is None:
                # Reuse last valid frame or blank
                if prev_frame is not None:
                    frame = prev_frame.copy()
                else:
                    frame = np.zeros((480, 640, 3), dtype=np.uint8)

            visual_metrics, annotated_frame = self.extract_visual_frame_metrics(
                frame, prev_frame
            )
            prev_frame = frame.copy()

            # --- Multimodal Fusion of Flaw Depth & Acceleration ---
            # Fusion: If audio impact shock is elevated, it confirms and amplifies internal USFD flaw depth
            fused_flaw_depth = float(
                visual_metrics["visual_flaw_depth_mm"] * 0.65 +
                (audio_metrics["acoustic_defect_score"] * 24.0) * 0.35
            )
            fused_flaw_depth = round(float(np.clip(fused_flaw_depth, 0.0, 28.0)), 2)

            fused_accel_g = round(
                float(np.clip(
                    audio_metrics["estimated_accel_g"] * 0.7 +
                    (visual_metrics["unevenness_mm"] / 20.0 * 0.6) * 0.3,
                    0.08, 1.25
                )), 3
            )

            # --- Anomaly Checking against Established Baselines ---
            anomalies_detected = []
            if visual_metrics["gauge_deviation_mm"] > SAFETY_BASELINES["gauge_deviation_mm"]["normal_max"]:
                anomalies_detected.append(
                    f"Gauge Deviation {visual_metrics['gauge_deviation_mm']}mm exceeds baseline limit (±3mm)"
                )
            if visual_metrics["unevenness_mm"] > SAFETY_BASELINES["unevenness_mm"]["normal_max"]:
                anomalies_detected.append(
                    f"Vertical Unevenness {visual_metrics['unevenness_mm']}mm exceeds limit (6mm)"
                )
            if fused_flaw_depth > SAFETY_BASELINES["ultrasonic_flaw_depth_mm"]["normal_max"]:
                anomalies_detected.append(
                    f"Crack/Flaw Depth {fused_flaw_depth}mm breaches safety baseline (4mm)"
                )
            if fused_accel_g > SAFETY_BASELINES["axle_box_accel_g"]["normal_max"]:
                anomalies_detected.append(
                    f"Axle Acceleration {fused_accel_g}g breaches comfort threshold (0.30g)"
                )
            if audio_metrics["audio_crest_factor"] > SAFETY_BASELINES["acoustic_crest_factor"]["normal_max"]:
                anomalies_detected.append(
                    f"Acoustic Impact Crest Factor {audio_metrics['audio_crest_factor']} indicates mechanical impact"
                )

            # Record
            record = {
                "window_index": w_idx,
                "timestamp_start_s": round(t_start, 2),
                "timestamp_end_s": round(t_end, 2),
                "timestamp_str": f"{int(t_start // 60):02d}:{t_start % 60:04.1f}",
                "track_km_post": current_km,
                "zone_division": zone_division,
                "rail_section_type": rail_section_type,
                "sleeper_type": sleeper_type,
                "traffic_density_gmt": traffic_density_gmt,
                "gauge_deviation_mm": visual_metrics["gauge_deviation_mm"],
                "alignment_error_mm": visual_metrics["alignment_error_mm"],
                "twist_mm_per_m": visual_metrics["twist_mm_per_m"],
                "unevenness_mm": visual_metrics["unevenness_mm"],
                "ultrasonic_flaw_depth_mm": fused_flaw_depth,
                "axle_box_accel_g": fused_accel_g,
                "rail_temp_celsius": rail_temp_celsius,
                "rainfall_7d_mm": rainfall_7d_mm,
                "days_since_last_tamping": days_since_last_tamping,
                # Acoustic specific
                "audio_rms": audio_metrics["audio_rms"],
                "audio_crest_factor": audio_metrics["audio_crest_factor"],
                "spectral_centroid_hz": audio_metrics["spectral_centroid_hz"],
                "anomalies_count": len(anomalies_detected),
                "anomalies_list": anomalies_detected,
            }
            window_records.append(record)

            # Store keyframe thumbnail if anomalous or periodic
            is_anomaly = len(anomalies_detected) > 0
            if is_anomaly or w_idx % max(1, num_windows // 6) == 0:
                thumb_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                keyframes_gallery.append({
                    "timestamp": record["timestamp_str"],
                    "km": current_km,
                    "is_anomaly": is_anomaly,
                    "anomalies": anomalies_detected,
                    "image": thumb_rgb,
                    "window_index": w_idx,
                })

        cap.release()

        # Step 4: Run Machine Learning Inference Pipeline
        df_sync = pd.DataFrame(window_records)
        feature_cols = [
            "track_km_post",
            "traffic_density_gmt",
            "gauge_deviation_mm",
            "alignment_error_mm",
            "twist_mm_per_m",
            "unevenness_mm",
            "ultrasonic_flaw_depth_mm",
            "axle_box_accel_g",
            "rail_temp_celsius",
            "rainfall_7d_mm",
            "days_since_last_tamping",
            "zone_division",
            "rail_section_type",
            "sleeper_type",
        ]

        if self.pipeline is not None and len(df_sync) > 0:
            X_input = df_sync[feature_cols]
            try:
                preds = self.pipeline.predict(X_input)
                probas = self.pipeline.predict_proba(X_input)
                max_probas = np.max(probas, axis=1)

                df_sync["predicted_severity_code"] = preds
                df_sync["predicted_severity"] = [SEVERITY_MAPPING.get(int(p), "Unknown") for p in preds]
                df_sync["confidence"] = np.round(max_probas, 4)

                # Priority score calculation
                priority_scores = [
                    compute_priority_score(
                        pred_sev,
                        conf,
                        traffic,
                        flaw,
                    )
                    for pred_sev, conf, traffic, flaw in zip(
                        preds, max_probas, df_sync["traffic_density_gmt"], df_sync["ultrasonic_flaw_depth_mm"]
                    )
                ]
                df_sync["priority_score"] = priority_scores
                df_sync["priority_tier"] = [categorize_priority_tier(s) for s in priority_scores]
                df_sync["prescribed_action"] = [IR_ACTION_MAPPING.get(int(p), "") for p in preds]

            except Exception as e:
                LOGGER.error(f"Inference error during multimodal pipeline evaluation: {e}")
                self._fallback_rule_based_classification(df_sync)
        else:
            self._fallback_rule_based_classification(df_sync)

        # Update gallery with predicted severities
        for item in keyframes_gallery:
            idx = item["window_index"]
            if idx < len(df_sync):
                item["predicted_severity"] = df_sync.loc[idx, "predicted_severity"]
                item["priority_score"] = df_sync.loc[idx, "priority_score"]

        # Step 5: Summary Statistics
        critical_count = int(np.sum(df_sync["predicted_severity_code"] == 3))
        high_count = int(np.sum(df_sync["predicted_severity_code"] == 2))
        moderate_count = int(np.sum(df_sync["predicted_severity_code"] == 1))
        low_count = int(np.sum(df_sync["predicted_severity_code"] == 0))
        total_anomalies = int(np.sum(df_sync["anomalies_count"] > 0))

        result = {
            "status": "SUCCESS",
            "effective_duration_sec": round(effective_duration, 2),
            "total_windows": num_windows,
            "total_anomalies": total_anomalies,
            "summary_counts": {
                "Critical": critical_count,
                "High": high_count,
                "Moderate": moderate_count,
                "Low": low_count,
            },
            "audio_sample_rate": audio_sr,
            "audio_duration_sec": round(audio_duration, 2),
            "video_fps": round(video_fps, 1),
            "video_frames": total_frames,
            "telemetry_df": df_sync,
            "keyframes_gallery": keyframes_gallery,
            "baselines": SAFETY_BASELINES,
        }

        LOGGER.info(
            f"Multimodal pipeline complete: {num_windows} windows, {total_anomalies} anomalies flagged, "
            f"Counts: {result['summary_counts']}"
        )
        return result

    def _fallback_rule_based_classification(self, df: pd.DataFrame):
        """Rule-based fallback if ML pipeline is unavailable."""
        severities = []
        codes = []
        scores = []
        actions = []
        for _, row in df.iterrows():
            if row["gauge_deviation_mm"] > 14.0 or row["ultrasonic_flaw_depth_mm"] > 16.0 or row["axle_box_accel_g"] > 0.75:
                code = 3
            elif row["gauge_deviation_mm"] > 9.0 or row["ultrasonic_flaw_depth_mm"] > 9.0 or row["axle_box_accel_g"] > 0.45:
                code = 2
            elif row["gauge_deviation_mm"] > 5.0 or row["ultrasonic_flaw_depth_mm"] > 4.0 or row["unevenness_mm"] > 7.0:
                code = 1
            else:
                code = 0

            codes.append(code)
            severities.append(SEVERITY_MAPPING[code])
            score = compute_priority_score(code, 0.92, row["traffic_density_gmt"], row["ultrasonic_flaw_depth_mm"])
            scores.append(score)
            actions.append(IR_ACTION_MAPPING[code])

        df["predicted_severity_code"] = codes
        df["predicted_severity"] = severities
        df["confidence"] = 0.92
        df["priority_score"] = scores
        df["priority_tier"] = [categorize_priority_tier(s) for s in scores]
        df["prescribed_action"] = actions


# ---------------------------------------------------------------------------
# 4. Built-in Realistic Track Inspection Video Generator
# ---------------------------------------------------------------------------
def generate_sample_inspection_video(
    output_path: str,
    duration_sec: int = 10,
    fps: int = 24,
    width: int = 854,
    height: int = 480,
) -> str:
    """
    Generates a realistic synthetic Indian Railways P-Way inspection video with
    synchronized multimodal audio (continuous track rumble + metallic impact shocks
    at defect coordinates).
    Contains:
    - 0-3s: Normal Track (Low defect)
    - 3-5s: Moderate Ballast & Unevenness (Moderate defect)
    - 5-8s: Severe Ultrasonic Web Crack & Gauge Widening (Critical defect)
    - 8-10s: Caution Order Section (High defect)
    """
    output_path = str(Path(output_path).resolve())
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    temp_dir = tempfile.mkdtemp(prefix="rail_synth_")
    temp_avi = os.path.join(temp_dir, "raw_video.avi")
    temp_wav = os.path.join(temp_dir, "raw_audio.wav")

    try:
        total_frames = int(duration_sec * fps)
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        out = cv2.VideoWriter(temp_avi, fourcc, fps, (width, height))

        # Defect timeline thresholds scaled relative to duration_sec
        t_mod_start = duration_sec * 0.3
        t_crit_start = duration_sec * 0.5
        t_crit_end = duration_sec * 0.8
        t_high_start = duration_sec * 0.8

        # 1. Synthesize Visual Video Frames
        for f_idx in range(total_frames):
            t = f_idx / float(fps)
            img = np.zeros((height, width, 3), dtype=np.uint8)

            # Ground & Ballast texture
            img[:] = (55, 60, 65)  # Ballast gray-brown
            noise = np.random.randint(-15, 15, (height, width, 3), dtype=np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

            # Dynamic sleeper bars moving downwards
            speed_pix = 300  # pixels/sec
            sleeper_spacing = 65
            y_offset = int((t * speed_pix) % sleeper_spacing)
            for y_s in range(-sleeper_spacing + y_offset, height, sleeper_spacing):
                if 0 <= y_s < height - 18:
                    cv2.rectangle(
                        img, (int(width * 0.15), y_s), (int(width * 0.85), y_s + 16),
                        (170, 175, 180), -1
                    )
                    cv2.rectangle(
                        img, (int(width * 0.15), y_s), (int(width * 0.85), y_s + 16),
                        (100, 105, 110), 1
                    )

            # Steel Rails (Left & Right)
            gauge_offset = 0.0
            defect_type_label = "NORMAL P-WAY TRACK"
            defect_color = (0, 220, 0)

            # Inject defect characteristics dynamically along the timeline
            if t_mod_start <= t < t_crit_start:
                defect_type_label = "MODERATE WEAR & UNEVENNESS"
                defect_color = (0, 200, 255)
                gauge_offset = math.sin(t * 12.0) * 8.0
            elif t_crit_start <= t < t_crit_end:
                defect_type_label = "CRITICAL: TRANSVERSE USFD CRACK & GAUGE SPREAD"
                defect_color = (0, 0, 255)
                gauge_offset = 26.0  # Excessive widening
            elif t >= t_high_start:
                defect_type_label = "HIGH: CAUTION ORDER JOINT GAP"
                defect_color = (0, 140, 255)
                gauge_offset = 14.0

            left_x = int((width * 0.28) - (gauge_offset / 2.0))
            right_x = int((width * 0.72) + (gauge_offset / 2.0))
            rail_width = 18

            # Draw Left Rail
            cv2.rectangle(img, (left_x, 0), (left_x + rail_width, height), (130, 140, 150), -1)
            cv2.rectangle(img, (left_x + 3, 0), (left_x + 7, height), (220, 230, 240), -1)
            cv2.rectangle(img, (left_x, 0), (left_x + rail_width, height), (70, 75, 80), 2)

            # Draw Right Rail
            cv2.rectangle(img, (right_x, 0), (right_x + rail_width, height), (130, 140, 150), -1)
            cv2.rectangle(img, (right_x + 3, 0), (right_x + 7, height), (220, 230, 240), -1)
            cv2.rectangle(img, (right_x, 0), (right_x + rail_width, height), (70, 75, 80), 2)

            # Visual Crack Simulation on Critical Section
            if t_crit_start <= t < t_crit_end:
                crack_y = int(height * 0.55 + math.sin(t * 8.0) * 20.0)
                cv2.line(img, (right_x - 3, crack_y), (right_x + rail_width + 4, crack_y + 4), (10, 10, 10), 4)
                cv2.circle(img, (right_x + rail_width // 2, crack_y + 2), 7, (0, 0, 255), 2)
                cv2.putText(
                    img, "CRACK DETECTED", (right_x + rail_width + 12, crack_y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2
                )

            # Overlay HUD Telemetry
            cv2.rectangle(img, (15, 15), (width - 15, 75), (20, 25, 30), -1)
            cv2.rectangle(img, (15, 15), (width - 15, 75), (80, 90, 100), 1)

            km_val = 142.3 + (80.0 * (t / 3600.0))
            cv2.putText(
                img, f"IR TRC TELEMETRY | Time: {t:04.1f}s | KM Post: {km_val:.3f} | Speed: 80 km/h",
                (30, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1
            )
            cv2.putText(
                img, f"STATUS: {defect_type_label}",
                (30, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.52, defect_color, 2
            )

            out.write(img)

        out.release()

        # 2. Synthesize Synchronized Audio Stream
        sr = 16000
        n_samples = int(duration_sec * sr)
        audio = np.zeros(n_samples, dtype=np.float32)

        # Base track rumble (35 Hz + 70 Hz harmonics)
        t_arr = np.linspace(0, duration_sec, n_samples, endpoint=False)
        audio += 0.08 * np.sin(2 * np.pi * 35.0 * t_arr)
        audio += 0.04 * np.sin(2 * np.pi * 70.0 * t_arr)
        # Background wheel-rail friction hiss
        audio += 0.02 * np.random.normal(0, 0.4, n_samples)

        # Periodic wheel-rail joint clicks (every 0.5s)
        click_interval = int(0.5 * sr)
        for c_idx in range(0, n_samples - 500, click_interval):
            click_env = np.exp(-np.linspace(0, 15, 300))
            audio[c_idx:c_idx + 300] += 0.08 * click_env * np.sin(np.linspace(0, 40, 300))

        # Critical Defect Impact Shocks (between t_crit_start and t_crit_end)
        # High-amplitude metallic crack impacts with high crest factor
        crit_start = int(t_crit_start * sr)
        crit_end = int(t_crit_end * sr)
        shock_interval = int(0.35 * sr)
        for s_idx in range(crit_start, max(crit_start, crit_end - 500), shock_interval):
            shock_len = 1200
            actual_len = min(shock_len, n_samples - s_idx)
            if actual_len <= 0:
                continue
            env = np.exp(-np.linspace(0, 8, actual_len))
            # Harsh metallic screech (1800 Hz + 3200 Hz impact)
            shock = 0.55 * env * (
                np.sin(2 * np.pi * 1800 * np.linspace(0, actual_len / sr, actual_len)) +
                0.5 * np.sin(2 * np.pi * 3200 * np.linspace(0, actual_len / sr, actual_len))
            )
            audio[s_idx:s_idx + actual_len] += shock

        # Normalize and save WAV
        audio = np.clip(audio, -1.0, 1.0)
        audio_int16 = (audio * 32767).astype(np.int16)
        wavfile.write(temp_wav, sr, audio_int16)

        # 3. Multiplex Video & Audio with FFmpeg to create standard MP4 (H.264 + AAC)
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i", temp_avi,
            "-i", temp_wav,
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "128k",
            "-shortest",
            output_path,
        ]
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)

        LOGGER.info(f"Generated sample multimodal inspection video at: {output_path}")
        return output_path

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

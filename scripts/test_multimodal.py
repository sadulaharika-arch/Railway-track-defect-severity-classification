import sys
from pathlib import Path
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.multimodal_processor import generate_sample_inspection_video, MultimodalVideoProcessor

output_video = str(PROJECT_ROOT / "app" / "assets" / "sample_inspection_video.mp4")
print(f"Generating sample inspection video at: {output_video}...")
vid_path = generate_sample_inspection_video(output_video, duration_sec=8)
print(f"Video created: {vid_path}, size: {Path(vid_path).stat().st_size} bytes")

model_path = PROJECT_ROOT / "models" / "champion_track_defect_pipeline.joblib"
print(f"Loading pipeline from {model_path}...")
pipeline = joblib.load(model_path)

processor = MultimodalVideoProcessor(pipeline=pipeline)
print("Processing video through multimodal synchronized pipeline...")
res = processor.process_video(vid_path, window_duration_sec=1.0)

print("\n=== MULTIMODAL PROCESSING RESULTS ===")
print("Effective Duration:", res["effective_duration_sec"], "s")
print("Total Windows:", res["total_windows"])
print("Total Anomalies:", res["total_anomalies"])
print("Summary Counts:", res["summary_counts"])
print("\nFirst 3 Telemetry Windows:")
print(res["telemetry_df"][["timestamp_str", "track_km_post", "gauge_deviation_mm", "ultrasonic_flaw_depth_mm", "axle_box_accel_g", "predicted_severity", "priority_score"]].to_string())
print("\nSUCCESS!")

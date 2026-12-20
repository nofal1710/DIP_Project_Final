"""Re-run every experiment in order (about 25-35 minutes on a laptop).

    cd experiments
    python run_all.py
"""
import os
import runpy
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SCRIPTS = ["exp0_analysis.py", "exp_scratch_vs_opencv.py", "exp1_intensity_histogram.py",
           "exp2_spatial_filters.py", "exp3_frequency.py", "exp4_processing_order.py",
           "exp5_final_evaluation.py",
           # v2 (adaptive pipeline): tuned on dev in 6-10, frozen at the end of 10
           "exp6_detection.py", "exp7_noise.py", "exp8_restoration.py", "exp9_illumination.py",
           "exp10_adaptive_pipeline.py",
           # held-out test of v1 and v2, run once after both are frozen
           "exp11_final_test.py"]

if __name__ == "__main__":
    log = os.path.join(os.path.dirname(HERE), "results", "experiment_log.jsonl")
    if os.path.exists(log):
        os.remove(log)
    os.chdir(HERE)
    for s in SCRIPTS:
        t = time.time()
        print(f"\n===== {s} =====")
        runpy.run_path(os.path.join(HERE, s), run_name="__main__")
        print(f"----- {s} done in {time.time() - t:.1f} s")

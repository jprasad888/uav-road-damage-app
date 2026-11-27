"""Time one prediction on this computer's CPU.

Usage:  python scripts/cpu_timing.py static/samples/<image>.jpg
Prints the CPU model, then the median time of 10 predictions after 2 warm-up runs.
"""
import platform
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import Detector, decode_image   # noqa: E402

img_path = Path(sys.argv[1]) if len(sys.argv) > 1 else next((Path(__file__).resolve().parents[1] / "static" / "samples").glob("*.jpg"))
det = Detector(device="cpu")
img = decode_image(img_path.read_bytes())

for _ in range(2):                       # warm-up (first call builds the graph and allocates memory)
    det.predict_array(img)
times = []
for _ in range(10):
    t0 = time.perf_counter()
    det.predict_array(img)
    times.append((time.perf_counter() - t0) * 1000)

import torch                             # noqa: E402
print(f"CPU: {platform.processor() or platform.machine()} | {platform.system()} {platform.release()} | torch threads: {torch.get_num_threads()}")
print(f"Image: {img_path.name} ({img.shape[1]}x{img.shape[0]})  model: {det.cfg['architecture']}  imgsz: {det.imgsz}")
print(f"One prediction on CPU: median {statistics.median(times):.0f} ms  (min {min(times):.0f}, max {max(times):.0f}, 10 runs)")

# #!/usr/bin/env python3
# """Benchmark compare single vs multiprocess with statistics."""

# import subprocess
# import sys
# import time
# import re
# import numpy as np
# import select
# from pathlib import Path

# ROOT = Path(__file__).resolve().parent
# SINGLE = ROOT / "single_process_forecast_pi.py"
# MULTI = ROOT / "multiprocess_forecast_pi.py"

# # 🔥 FIX regex mạnh hơn
# LAT_PATTERN = re.compile(r"lat(?:ency)?\s*=\s*([0-9.]+)")


# def run_and_collect(cmd, seconds=10):
#     proc = subprocess.Popen(
#         [sys.executable, str(cmd)],
#         stdout=subprocess.PIPE,
#         stderr=subprocess.STDOUT,
#         text=True,
#         bufsize=1,
#     )

#     latencies = []
#     t0 = time.time()

#     try:
#         while time.time() - t0 < seconds:
#             # 🔥 FIX: non-blocking read
#             ready, _, _ = select.select([proc.stdout], [], [], 0.5)

#             if ready:
#                 line = proc.stdout.readline()
#                 if not line:
#                     continue

#                 print(line.rstrip())

#                 match = LAT_PATTERN.search(line)
#                 if match:
#                     latencies.append(float(match.group(1)))

#     finally:
#         proc.terminate()
#         try:
#             proc.wait(timeout=3)
#         except:
#             proc.kill()

#     return latencies


# def summarize(name, latencies):
#     if len(latencies) == 0:
#         print(f"{name}: No data")
#         return

#     lat = np.array(latencies)

#     print(f"\n===== {name} =====")
#     print(f"Samples        : {len(lat)}")
#     print(f"Mean latency   : {lat.mean():.3f} ms")
#     print(f"Min latency    : {lat.min():.3f} ms")
#     print(f"Max latency    : {lat.max():.3f} ms")
#     print(f"Std (stability): {lat.std():.3f} ms")


# def main():
#     print("===== RUN SINGLE =====")
#     single_lat = run_and_collect(SINGLE, seconds=10)

#     print("\n===== RUN MULTIPROCESS =====")
#     multi_lat = run_and_collect(MULTI, seconds=10)

#     print("\n===== SUMMARY =====")
#     summarize("Single Process", single_lat)
#     summarize("Multiprocess", multi_lat)


# if __name__ == "__main__":
#     main()

# !/usr/bin/env python3
"""Benchmark Single vs Multithreading vs Multiprocessing"""

import subprocess
import sys
import time
import re
import numpy as np
import select
from pathlib import Path

ROOT = Path(__file__).resolve().parent

SINGLE = ROOT / "single_process_forecast_pi.py"
THREAD = ROOT / "multithread_forecast_pi.py"
MULTI  = ROOT / "multiprocess_forecast_pi.py"

# bắt cả latency=... và lat=...
LAT_PATTERN = re.compile(r"lat(?:ency)?\s*=\s*([0-9.]+)")


def run_and_collect(cmd, seconds=10):
    proc = subprocess.Popen(
        [sys.executable, str(cmd)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    latencies = []
    t0 = time.time()

    try:
        while time.time() - t0 < seconds:
            ready, _, _ = select.select([proc.stdout], [], [], 0.5)

            if ready:
                line = proc.stdout.readline()
                if not line:
                    continue

                print(line.rstrip())

                match = LAT_PATTERN.search(line)
                if match:
                    latencies.append(float(match.group(1)))

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except:
            proc.kill()

    return latencies, seconds


def compute_metrics(latencies, duration):
    if len(latencies) == 0:
        return None

    lat = np.array(latencies)

    mean_lat = lat.mean()
    max_lat = lat.max()

    # throughput = số inference / giây
    throughput = len(latencies) / duration

    return {
        "samples": len(latencies),
        "mean": mean_lat,
        "max": max_lat,
        "throughput": throughput,
    }


def print_table(results):
    print("\n================ BENCHMARK TABLE ================\n")
    print(f"{'Method':<20} {'Mean Lat (ms)':<15} {'Max Lat (ms)':<15} {'Throughput (Hz)':<15}")

    for name, res in results.items():
        if res is None:
            print(f"{name:<20} {'No data':<15}")
        else:
            print(
                f"{name:<20} "
                f"{res['mean']:<15.3f} "
                f"{res['max']:<15.3f} "
                f"{res['throughput']:<15.3f}"
            )


def main():
    results = {}

    print("===== RUN SINGLE PROCESS =====")
    lat, dur = run_and_collect(SINGLE, seconds=10)
    results["Single Process"] = compute_metrics(lat, dur)

    print("\n===== RUN MULTITHREADING =====")
    lat, dur = run_and_collect(THREAD, seconds=10)
    results["Multithreading"] = compute_metrics(lat, dur)

    print("\n===== RUN MULTIPROCESS =====")
    lat, dur = run_and_collect(MULTI, seconds=10)
    results["Multiprocessing"] = compute_metrics(lat, dur)

    print_table(results)


if __name__ == "__main__":
    main()   
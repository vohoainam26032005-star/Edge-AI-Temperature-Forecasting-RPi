#!/usr/bin/env python3

import csv
import json
import os
import time
import threading
import queue
from collections import deque
from statistics import mean

import numpy as np

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    from tensorflow.lite import Interpreter

MODEL_PATH = "models_out/forecast_int8.tflite"
META_PATH = "ts_supervised/meta.json"
CSV_PATH = "temperature_dataset/raw/temperature_log.csv"

POLL_SECONDS = 1.0

data_queue = queue.Queue(maxsize=8)
result_queue = queue.Queue(maxsize=8)


# ===================== COMMON =====================

def load_meta():
    with open(META_PATH, "r") as f:
        meta = json.load(f)
    return meta


def load_latest_window(window_size):
    values = deque(maxlen=window_size)
    with open(CSV_PATH, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            values.append(float(row["temperature_c"]))
    return np.asarray(values, dtype=np.float32)


def preprocess(window, meta, input_details):
    x_mean = meta.get("mu", 0.0)
    x_std = meta.get("sigma", 1.0)

    x = ((window - x_mean) / x_std).reshape(1, len(window), 1)

    scale, zero_point = input_details["quantization"]
    x = np.round(x / scale + zero_point).astype(np.int8)

    return x


def postprocess(output, output_details, meta):
    y = output.astype(np.float32)

    scale, zero_point = output_details["quantization"]
    y = (y - zero_point) * scale

    y = y * meta["sigma"] + meta["mu"]

    return y.reshape(-1)


# ===================== THREADS =====================

def acquisition_thread(meta):
    print("[Thread-Acq] started")

    window_size = int(meta["L"])

    while True:
        window = load_latest_window(window_size)

        try:
            data_queue.put(window, block=False)
        except:
            try:
                data_queue.get_nowait()
                data_queue.put(window, block=False)
            except:
                pass

        time.sleep(POLL_SECONDS)


def inference_thread(meta):
    print("[Thread-Infer] started")

    interpreter = Interpreter(model_path=MODEL_PATH, num_threads=2)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    while True:
        window = data_queue.get()

        t0 = time.perf_counter()

        x = preprocess(window, meta, input_details)

        interpreter.set_tensor(input_details["index"], x)
        interpreter.invoke()

        raw = interpreter.get_tensor(output_details["index"])
        pred = postprocess(raw, output_details, meta)

        latency = (time.perf_counter() - t0) * 1000

        result = {
            "pred": pred,
            "latency": latency
        }

        try:
            result_queue.put(result, block=False)
        except:
            try:
                result_queue.get_nowait()
                result_queue.put(result, block=False)
            except:
                pass


def logger_thread():
    print("[Thread-Logger] started")

    lat_hist = deque(maxlen=20)

    while True:
        result = result_queue.get()

        lat_hist.append(result["latency"])
        avg = sum(lat_hist) / len(lat_hist)

        print(
            f"[Thread] lat={result['latency']:.3f} ms | avg20={avg:.3f}",
            flush=True
        )


# ===================== MAIN =====================

def main():
    meta = load_meta()

    t1 = threading.Thread(target=acquisition_thread, args=(meta,), daemon=True)
    t2 = threading.Thread(target=inference_thread, args=(meta,), daemon=True)
    t3 = threading.Thread(target=logger_thread, daemon=True)

    t1.start()
    t2.start()
    t3.start()

    while True:
        time.sleep(1)


if __name__ == "__main__":
    main()
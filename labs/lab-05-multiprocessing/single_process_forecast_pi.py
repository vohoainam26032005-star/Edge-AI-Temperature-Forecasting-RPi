#!/usr/bin/env python3

import csv
import json
import os
import time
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
OUTPUT_JSON = "latest_forecast_single.json"
POLL_SECONDS = 2.0
WARMUP = 3


def load_meta(meta_path: str) -> dict:
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    meta.setdefault("L", 24)
    meta.setdefault("H", 1)

    # 🔥 FIX DUY NHẤT
    meta["x_mean"] = meta.get("x_mean", meta.get("mu", 0.0))
    meta["x_std"]  = meta.get("x_std",  meta.get("sigma", 1.0))

    meta["y_mean"] = meta.get("y_mean", meta["x_mean"])
    meta["y_std"]  = meta.get("y_std",  meta["x_std"])

    return meta


def load_latest_window(csv_path: str, window_size: int) -> np.ndarray:
    values = deque(maxlen=window_size)
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            values.append(float(row["temperature_c"]))
    if len(values) < window_size:
        raise ValueError(f"Can it nhat {window_size} mau nhiet do trong CSV")
    return np.asarray(values, dtype=np.float32)


def preprocess(window: np.ndarray, meta: dict, input_details: dict) -> np.ndarray:
    x_mean = float(meta.get("x_mean", 0.0))
    x_std = float(meta.get("x_std", 1.0))
    if abs(x_std) < 1e-8:
        x_std = 1.0
    x = (window - x_mean) / x_std
    x = x.reshape(1, len(window), 1).astype(np.float32)

    dtype = input_details["dtype"]
    if dtype == np.int8:
        scale, zero_point = input_details["quantization"]
        if scale == 0:
            raise ValueError("Input quantization scale = 0")
        x = np.round(x / scale + zero_point).astype(np.int8)
    elif dtype == np.uint8:
        scale, zero_point = input_details["quantization"]
        if scale == 0:
            raise ValueError("Input quantization scale = 0")
        x = np.round(x / scale + zero_point).astype(np.uint8)
    else:
        x = x.astype(dtype)
    return x


def postprocess(output: np.ndarray, output_details: dict, meta: dict) -> np.ndarray:
    y = output.astype(np.float32)
    dtype = output_details["dtype"]

    if dtype in (np.int8, np.uint8):
        scale, zero_point = output_details["quantization"]
        y = (y - zero_point) * scale

    y_mean = float(meta.get("y_mean", 0.0))
    y_std = float(meta.get("y_std", 1.0))
    if abs(y_std) < 1e-8:
        y_std = 1.0

    y = y * y_std + y_mean
    return y.reshape(-1)


def save_result(path: str, pred: np.ndarray, latency_ms: float, window: np.ndarray) -> None:
    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "input_window_mean": float(mean(window.tolist())),
        "prediction": [float(v) for v in pred.tolist()],
        "latency_ms": float(latency_ms),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def main() -> None:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Khong tim thay model: {MODEL_PATH}")

    meta = load_meta(META_PATH)
    window_size = int(meta["L"])

    interpreter = Interpreter(model_path=MODEL_PATH, num_threads=2)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    print("[Single] Da nap model. Bat dau du bao nhiet do...")

    for _ in range(WARMUP):
        window = load_latest_window(CSV_PATH, window_size)
        x = preprocess(window, meta, input_details)
        interpreter.set_tensor(input_details["index"], x)
        interpreter.invoke()

    while True:
        t0 = time.perf_counter()

        window = load_latest_window(CSV_PATH, window_size)
        x = preprocess(window, meta, input_details)

        interpreter.set_tensor(input_details["index"], x)
        interpreter.invoke()

        raw_output = interpreter.get_tensor(output_details["index"])
        pred = postprocess(raw_output, output_details, meta)

        latency_ms = (time.perf_counter() - t0) * 1000.0

        print(f"[Single] Pred={pred.tolist()} | latency={latency_ms:.3f} ms", flush=True)       
        save_result(OUTPUT_JSON, pred, latency_ms, window)
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
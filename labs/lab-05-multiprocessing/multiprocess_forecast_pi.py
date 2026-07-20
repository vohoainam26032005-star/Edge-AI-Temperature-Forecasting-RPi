#!/usr/bin/env python3

import csv
import json
import os
import time
import multiprocessing as mp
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
OUTPUT_JSON = "latest_forecast_multi.json"
POLL_SECONDS = 1.0
QUEUE_SIZE = 8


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
        raise ValueError(f"CSV phai co it nhat {window_size} mau")
    return np.asarray(values, dtype=np.float32)


def preprocess(window: np.ndarray, meta: dict, input_details: dict) -> np.ndarray:
    x_mean = float(meta.get("x_mean", 0.0))
    x_std = float(meta.get("x_std", 1.0))
    if abs(x_std) < 1e-8:
        x_std = 1.0
    x = ((window - x_mean) / x_std).reshape(1, len(window), 1).astype(np.float32)

    dtype = input_details["dtype"]
    if dtype == np.int8:
        scale, zero_point = input_details["quantization"]
        x = np.round(x / scale + zero_point).astype(np.int8)
    elif dtype == np.uint8:
        scale, zero_point = input_details["quantization"]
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

    return (y * y_std + y_mean).reshape(-1)


def data_acquisition_worker(data_queue: mp.Queue, stop_event: mp.Event, meta: dict) -> None:
    window_size = int(meta["L"])
    print("[Acq] Worker started")

    while not stop_event.is_set():
        try:
            window = load_latest_window(CSV_PATH, window_size)

            payload = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "window": window,
            }

            if data_queue.full():
                try:
                    data_queue.get_nowait()
                except:
                    pass

            data_queue.put(payload)
            time.sleep(POLL_SECONDS)

        except Exception as e:
            print(f"[Acq] Loi: {e}")
            time.sleep(1.0)

    print("[Acq] Worker stopped")


def inference_worker(data_queue: mp.Queue, result_queue: mp.Queue, stop_event: mp.Event, meta: dict) -> None:
    interpreter = Interpreter(model_path=MODEL_PATH, num_threads=2)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    print("[Infer] Worker started")

    while not stop_event.is_set():
        try:
            item = data_queue.get(timeout=0.5)
        except:
            continue

        t0 = time.perf_counter()

        x = preprocess(item["window"], meta, input_details)

        interpreter.set_tensor(input_details["index"], x)
        interpreter.invoke()

        raw_output = interpreter.get_tensor(output_details["index"])
        pred = postprocess(raw_output, output_details, meta)

        latency_ms = (time.perf_counter() - t0) * 1000.0

        result = {
            "timestamp": item["timestamp"],
            "window_mean": float(np.mean(item["window"])),
            "prediction": pred.tolist(),
            "latency_ms": float(latency_ms),
        }

        if result_queue.full():
            try:
                result_queue.get_nowait()
            except:
                pass

        result_queue.put(result)

    print("[Infer] Worker stopped")


def logger_worker(result_queue: mp.Queue, stop_event: mp.Event) -> None:
    print("[Logger] Worker started")

    lat_hist = deque(maxlen=20)

    while not stop_event.is_set():
        try:
            result = result_queue.get(timeout=0.5)
        except:
            continue

        lat_hist.append(result["latency_ms"])
        avg_lat = sum(lat_hist) / len(lat_hist)

        print(
        f"[Logger] {result['timestamp']} | pred={result['prediction']} | "
    f"lat={result['latency_ms']:.3f} ms | avg20={avg_lat:.3f} ms",
    flush=True
)

        with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

    print("[Logger] Worker stopped")


def main() -> None:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Khong tim thay model: {MODEL_PATH}")

    meta = load_meta(META_PATH)

    data_queue = mp.Queue(maxsize=QUEUE_SIZE)
    result_queue = mp.Queue(maxsize=QUEUE_SIZE)
    stop_event = mp.Event()

    workers = [
        mp.Process(target=data_acquisition_worker, args=(data_queue, stop_event, meta), daemon=True),
        mp.Process(target=inference_worker, args=(data_queue, result_queue, stop_event, meta), daemon=True),
        mp.Process(target=logger_worker, args=(result_queue, stop_event), daemon=True),
    ]

    for p in workers:
        p.start()

    print("[Main] Multiprocess forecasting dang chay. Nhan Ctrl+C de dung.")

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[Main] Dang dung...")
        stop_event.set()

        for p in workers:
            p.join(timeout=3.0)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
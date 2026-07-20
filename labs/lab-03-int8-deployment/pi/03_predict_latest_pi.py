import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf

CSV_PATH = "temperature_dataset/raw/temperature_log.csv"
META_PATH = "ts_supervised/meta.json"
MODEL_PATH = "forecast_int8.tflite"

def norm(x, mu, sigma):
    return (x - mu) / (sigma + 1e-6)

def denorm(x, mu, sigma):
    return x * sigma + mu

def main():

    meta = json.load(open(META_PATH, "r"))
    mu, sigma = float(meta["mu"]), float(meta["sigma"])
    L, H = int(meta["L"]), int(meta["H"])

    df = pd.read_csv(CSV_PATH)

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    df = df.dropna(subset=["temperature_c"])

    temp = df["temperature_c"].astype(np.float32).to_numpy()

    if len(temp) < L:
        raise ValueError("Khong du du lieu >= L mau")

    x = temp[-L:]
    x_n = norm(x, mu, sigma)[None, :, None].astype(np.float32)

    itp = tf.lite.Interpreter(
        model_path=MODEL_PATH,
        num_threads=4
    )

    itp.allocate_tensors()

    inp = itp.get_input_details()[0]
    out = itp.get_output_details()[0]

    print("Input shape:", inp["shape"])
    print("Input dtype:", inp["dtype"])

    if inp["dtype"] in (np.int8, np.uint8):

        scale, zero = inp["quantization"]

        if scale > 0:
            xq = np.round(x_n / scale + zero).astype(inp["dtype"])
        else:
            xq = x_n.astype(inp["dtype"])

        itp.set_tensor(inp["index"], xq)

    else:
        itp.set_tensor(inp["index"], x_n.astype(inp["dtype"]))

    itp.invoke()

    y_raw = itp.get_tensor(out["index"])

    if out["dtype"] in (np.int8, np.uint8):

        scale_o, zero_o = out["quantization"]

        y_n = (y_raw.astype(np.float32) - zero_o) * scale_o

    else:
        y_n = y_raw.astype(np.float32)

    y = denorm(y_n[0], mu, sigma)

    print("Last temperature:", float(temp[-1]))
    print("Forecast next", H, "steps (degC):")

    for i, v in enumerate(y, start=1):
        print(i, float(v))

if __name__ == "__main__":
    main() 
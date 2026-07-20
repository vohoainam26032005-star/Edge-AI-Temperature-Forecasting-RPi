import os
import json
import numpy as np
import tensorflow as tf

Interpreter = tf.lite.Interpreter

MODEL_PATH = "forecast_int8.tflite"
DATA_DIR = "ts_supervised"
META_PATH = os.path.join(DATA_DIR, "meta.json")

def denorm(x, mu, sigma):
    return x * sigma + mu

def main():
    meta = json.load(open(META_PATH, "r"))
    mu, sigma = float(meta["mu"]), float(meta["sigma"])
    L, H = int(meta["L"]), int(meta["H"])

    X_test = np.load(os.path.join(DATA_DIR, "X_test.npy")).astype(np.float32)[..., None]
    x = X_test[0:1]

    itp = Interpreter(model_path=MODEL_PATH, num_threads=4)
    itp.allocate_tensors()

    inp = itp.get_input_details()[0]
    out = itp.get_output_details()[0]

    if inp["dtype"] in (np.int8, np.uint8):
        scale, zero = inp["quantization"]
        xq = np.round(x / scale + zero).astype(inp["dtype"])
        itp.set_tensor(inp["index"], xq)
    else:
        itp.set_tensor(inp["index"], x.astype(inp["dtype"]))

    itp.invoke()

    y_raw = itp.get_tensor(out["index"])

    if out["dtype"] in (np.int8, np.uint8):
        scale_o, zero_o = out["quantization"]
        y = (y_raw.astype(np.float32) - zero_o) * scale_o
    else:
        y = y_raw.astype(np.float32)

    y = y[0]
    y_degC = denorm(y, mu, sigma)

    print("L:", L, "H:", H)
    print("Forecast (degC):")
    for i, v in enumerate(y_degC, start=1):
        print(i, float(v))

if __name__ == "__main__":
    main()
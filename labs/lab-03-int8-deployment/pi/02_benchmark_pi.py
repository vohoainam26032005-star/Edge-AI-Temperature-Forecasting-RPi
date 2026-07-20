import time
import numpy as np
import tensorflow as tf

MODEL_PATH = "forecast_int8.tflite"
NUM_THREADS = 4
WARMUP = 30
N_RUNS = 500

def main():

    itp = tf.lite.Interpreter(
        model_path=MODEL_PATH,
        num_threads=NUM_THREADS
    )

    itp.allocate_tensors()

    inp = itp.get_input_details()[0]

    print("Input shape:", inp["shape"])
    print("Input dtype:", inp["dtype"])
    print("Quantization:", inp["quantization"])

    shape = inp["shape"]
    dtype = inp["dtype"]

    if dtype in (np.int8, np.uint8):
        scale, zero = inp["quantization"]
        x = np.full(shape, zero, dtype=dtype)
    else:
        x = np.zeros(shape, dtype=dtype)

    for _ in range(WARMUP):
        itp.set_tensor(inp["index"], x)
        itp.invoke()

    ts = []

    for _ in range(N_RUNS):
        itp.set_tensor(inp["index"], x)

        t0 = time.perf_counter()
        itp.invoke()
        t1 = time.perf_counter()

        ts.append((t1 - t0) * 1000.0)

    ts = np.array(ts)

    print("Threads:", NUM_THREADS)
    print("Runs:", N_RUNS)
    print("Mean(ms):", ts.mean())
    print("P50(ms):", np.percentile(ts, 50))
    print("P90(ms):", np.percentile(ts, 90))
    print("P99(ms):", np.percentile(ts, 99))
    print("Infer/sec:", 1000.0 / ts.mean())

if __name__ == "__main__":
    main()    
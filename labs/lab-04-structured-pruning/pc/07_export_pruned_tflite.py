import os
import numpy as np
import tensorflow as tf

# =========================
# CONFIG
# =========================
DATA_DIR = "ts_supervised"
MODEL_PATH = "models/pruned_best.keras"
OUT_DIR = "models_out"

FP32_OUT = os.path.join(OUT_DIR, "forecast_pruned_fp32.tflite")
INT8_OUT = os.path.join(OUT_DIR, "forecast_pruned_int8.tflite")

REP_SAMPLES = 1500
SEED = 42

# =========================
# Representative dataset
# =========================
def representative_dataset():
    X_train = np.load(os.path.join(DATA_DIR, "X_train.npy")).astype(np.float32)
    X_train = X_train[..., None]

    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(X_train))[:min(REP_SAMPLES, len(X_train))]

    for i in idx:
        yield [X_train[i:i+1]]

# =========================
# FP32 EXPORT (CNN → builtins only)
# =========================
def export_fp32(model):
    print("Converting FP32 (builtins only)...")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    # ✅ CNN chỉ cần builtins
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS
    ]

    tflite_model = converter.convert()

    with open(FP32_OUT, "wb") as f:
        f.write(tflite_model)

    print("Saved FP32:", FP32_OUT)
    print("Size:", len(tflite_model), "bytes")

# =========================
# INT8 EXPORT (FULL INT8)
# =========================
def export_int8(model):
    print("Converting FULL INT8...")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset

    # ✅ CHỈ INT8 builtins (quan trọng)
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8
    ]

    # ✅ ép input/output
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    try:
        tflite_model = converter.convert()
    except Exception as e:
        print("⚠️ Full INT8 failed → fallback mixed output float32")
        print("Error:", e)

        # fallback
        converter.inference_output_type = tf.float32
        tflite_model = converter.convert()

    with open(INT8_OUT, "wb") as f:
        f.write(tflite_model)

    print("Saved INT8:", INT8_OUT)
    print("Size:", len(tflite_model), "bytes")

# =========================
# MAIN
# =========================
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Loading pruned model...")
    model = tf.keras.models.load_model(MODEL_PATH)

    export_fp32(model)
    export_int8(model)

if __name__ == "__main__":
    main()   
import os
import numpy as np
import tensorflow as tf

DATA_DIR = "ts_supervised"
MODEL_PATH = "models/cnn_best.keras"
OUT_DIR = "models_out"
OUT_PATH = os.path.join(OUT_DIR, "forecast_int8.tflite")

REP_SAMPLES = 500

def representative_dataset():
    X_train = np.load(os.path.join(DATA_DIR, "X_train.npy")).astype(np.float32)
    X_train = X_train[..., None]

    for i in range(min(REP_SAMPLES, len(X_train))):
        yield [X_train[i:i+1]]

print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)

print("Converting to FULL INT8 (NO FLEX OPS)...")

converter = tf.lite.TFLiteConverter.from_keras_model(model)

# 🔥 BẮT BUỘC
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset

# 🔥 CHỈ dùng INT8 builtins
converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS_INT8
]

# 🔥 ép input/output về int8
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

tflite_model = converter.convert()

os.makedirs(OUT_DIR, exist_ok=True)

with open(OUT_PATH, "wb") as f:
    f.write(tflite_model)

print("Saved:", OUT_PATH)
print("Model size:", len(tflite_model), "bytes")  
import os
import tensorflow as tf

MODEL_PATH = "models/cnn_best.keras"
OUT_DIR = "models_out"
OUT_PATH = os.path.join(OUT_DIR, "forecast_fp32.tflite")

os.makedirs(OUT_DIR, exist_ok=True)

print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)

print("Converting to FP32 (TFLite builtins only)...")

converter = tf.lite.TFLiteConverter.from_keras_model(model)

# ✅ CNN không cần Flex ops
converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS
]

tflite_model = converter.convert()

with open(OUT_PATH, "wb") as f:
    f.write(tflite_model)

print("Saved:", OUT_PATH)
print("Model size:", len(tflite_model), "bytes") 
import numpy as np
import tensorflow as tf

MODEL_PATH = "models_out/forecast_int8.tflite"

# ===== LOAD MODEL =====
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

inp = interpreter.get_input_details()[0]
out = interpreter.get_output_details()[0]

print("===== MODEL INFO =====")
print("Input dtype:", inp["dtype"])
print("Input shape:", inp["shape"])
print("Input quant:", inp["quantization"])

print("Output dtype:", out["dtype"])
print("Output shape:", out["shape"])
print("Output quant:", out["quantization"])

# ===== TEST WITH RANDOM DATA =====
# shape đúng theo model
input_shape = inp["shape"]

# tạo input float32 giả lập (giống data thật)
x = np.random.randn(*input_shape).astype(np.float32)

# ===== QUANTIZE INPUT =====
if inp["dtype"] == np.int8:
    scale, zero = inp["quantization"]
    x_q = np.round(x / scale + zero).astype(np.int8)
elif inp["dtype"] == np.uint8:
    scale, zero = inp["quantization"]
    x_q = np.round(x / scale + zero).astype(np.uint8)
else:
    x_q = x.astype(inp["dtype"])

interpreter.set_tensor(inp["index"], x_q)

# ===== INFERENCE =====
interpreter.invoke()

y_q = interpreter.get_tensor(out["index"])

# ===== DEQUANTIZE OUTPUT =====
if out["dtype"] == np.int8:
    scale, zero = out["quantization"]
    y = (y_q.astype(np.float32) - zero) * scale
elif out["dtype"] == np.uint8:
    scale, zero = out["quantization"]
    y = (y_q.astype(np.float32) - zero) * scale
else:
    y = y_q.astype(np.float32)

print("\n===== TEST OUTPUT =====")
print("Raw output (quantized):", y_q)
print("Dequantized output:", y)
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
import tensorflow as tf

DATA_DIR = "ts_supervised"

# 🔥 đổi model nếu dùng CNN
MODEL_PATH = "models/cnn_best.keras" 
# MODEL_PATH = "models/lstm_best.keras"

# số điểm history hiển thị
HISTORY_TO_PLOT = 60

# ================= LOAD META =================
with open(os.path.join(DATA_DIR, "meta.json"), "r") as f:
    META = json.load(f)

MU = META["mu"]
SIGMA = META["sigma"]
L, H = META["L"], META["H"]

def denorm(x):
    return x * SIGMA + MU


def main():

    # ================= LOAD DATA =================
    X_test = np.load(os.path.join(DATA_DIR, "X_test.npy")).astype(np.float32)[..., None]
    Y_test = np.load(os.path.join(DATA_DIR, "Y_test.npy")).astype(np.float32)

    print("X_test:", X_test.shape)
    print("Y_test:", Y_test.shape)

    # ================= LOAD MODEL =================
    model = tf.keras.models.load_model(MODEL_PATH)

    # ================= PREDICT =================
    Y_pred = model.predict(X_test, verbose=0)

    # ================= METRICS =================
    y_true = denorm(Y_test.reshape(-1))
    y_pred = denorm(Y_pred.reshape(-1))

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    print("Model:", MODEL_PATH)
    print("MAE (degC):", mae)
    print("RMSE (degC):", rmse)

    # ================= SAVE METRICS =================
    os.makedirs("outputs", exist_ok=True)

    metrics = {
        "model": MODEL_PATH,
        "mae_degC": float(mae),
        "rmse_degC": float(rmse)
    }

    with open("outputs/test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # ================= PLOT =================
    n = len(X_test)

    samples_to_plot = [
        int(n * 0.1),
        int(n * 0.3),
        int(n * 0.5),
        int(n * 0.7),
        int(n * 0.9)
    ]

    for i in samples_to_plot:

        if i >= n:
            continue

        # tránh lỗi nếu HISTORY_TO_PLOT > L
        hist_len = min(HISTORY_TO_PLOT, L)

        past = denorm(X_test[i, -hist_len:, 0])
        true_f = denorm(Y_test[i])
        pred_f = denorm(Y_pred[i])

        plt.figure(figsize=(12, 5))

        # past
        plt.plot(range(hist_len), past, label="past")

        # true future
        plt.plot(
            range(hist_len, hist_len + H),
            true_f,
            marker="o",
            label="true_future"
        )

        # predicted future
        plt.plot(
            range(hist_len, hist_len + H),
            pred_f,
            marker="x",
            label="pred_future"
        )

        # separator
        plt.axvline(hist_len, linestyle="--", alpha=0.7)

        plt.xlabel("Time step")
        plt.ylabel("Temperature (°C)")
        plt.title(f"Forecast sample #{i}")

        plt.legend()
        plt.grid(alpha=0.3)

        plt.tight_layout()

        plt.savefig(f"outputs/forecast_{i}.png", dpi=150)
        plt.close()

    print("Saved plots to outputs/")


if __name__ == "__main__":
    main() 
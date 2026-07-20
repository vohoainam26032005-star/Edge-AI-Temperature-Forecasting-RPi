import os
import json
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA_DIR = "ts_supervised"
META_PATH = os.path.join(DATA_DIR, "meta.json")


def denorm(x, mu, sigma):
    return x * sigma + mu


def main():

    if not os.path.exists(META_PATH):
        raise FileNotFoundError("meta.json not found. Run dataset script first.")

    meta = json.load(open(META_PATH, "r", encoding="utf-8"))

    H = meta["H"]
    mu = meta["mu"]
    sigma = meta["sigma"]

    x_path = os.path.join(DATA_DIR, "X_test.npy")
    y_path = os.path.join(DATA_DIR, "Y_test.npy")

    if not os.path.exists(x_path) or not os.path.exists(y_path):
        raise FileNotFoundError("Test dataset not found in ts_supervised/")

    X_test = np.load(x_path).astype(np.float32)
    Y_test = np.load(y_path).astype(np.float32)

    print("X_test shape:", X_test.shape)
    print("Y_test shape:", Y_test.shape)
    print("Forecast horizon H:", H)

    if Y_test.shape[1] != H:
        raise ValueError(f"H mismatch: meta={H}, data={Y_test.shape[1]}")

    # ---- NAIVE FORECAST ----

    last = X_test[:, -1]

    Y_pred = np.repeat(last[:, None], H, axis=1)

    # ---- DENORMALIZE ----

    y_true = denorm(Y_test.reshape(-1), mu, sigma)
    y_pred = denorm(Y_pred.reshape(-1), mu, sigma)

    # ---- METRICS ----

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    print("\nNaive baseline")
    print("MAE (degC):", mae)
    print("RMSE (degC):", rmse)


if __name__ == "__main__":
    main() 
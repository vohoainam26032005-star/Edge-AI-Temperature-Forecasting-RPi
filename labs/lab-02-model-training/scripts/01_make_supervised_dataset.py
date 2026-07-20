import os
import json
import numpy as np
import pandas as pd

CSV_PATH = "temperature_dataset/raw/temperature_log.csv"
OUT_DIR = "ts_supervised"
os.makedirs(OUT_DIR, exist_ok=True)

# -------- PARAMETERS --------

L = 180   # 30 minutes history
H = 18    # 3 minutes forecast

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


def build_windows(series, L, H):

    X, Y = [], []

    for t in range(L - 1, len(series) - H):

        x = series[t - L + 1 : t + 1]
        y = series[t + 1 : t + 1 + H]

        X.append(x)
        Y.append(y)

    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)


def main():

    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)

    required_cols = {"timestamp", "temperature_c"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {required_cols}")

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    temp = df["temperature_c"].astype(np.float32).to_numpy()

    if len(temp) < L + H:
        raise ValueError(
            f"Dataset too small. Need at least {L+H} samples but got {len(temp)}"
        )

    print("Raw samples:", len(temp))
    print("Window L:", L, "H:", H)

    X, Y = build_windows(temp, L, H)

    print("X shape:", X.shape)
    print("Y shape:", Y.shape)

    n = len(X)

    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)
    n_test = n - n_train - n_val

    X_train = X[:n_train]
    Y_train = Y[:n_train]

    X_val = X[n_train:n_train+n_val]
    Y_val = Y[n_train:n_train+n_val]

    X_test = X[n_train+n_val:]
    Y_test = Y[n_train+n_val:]

    mu = float(X_train.mean())
    sigma = float(X_train.std() + 1e-6)

    def norm(a):
        return ((a - mu) / sigma).astype(np.float32)

    np.save(os.path.join(OUT_DIR, "X_train.npy"), norm(X_train))
    np.save(os.path.join(OUT_DIR, "Y_train.npy"), norm(Y_train))

    np.save(os.path.join(OUT_DIR, "X_val.npy"), norm(X_val))
    np.save(os.path.join(OUT_DIR, "Y_val.npy"), norm(Y_val))

    np.save(os.path.join(OUT_DIR, "X_test.npy"), norm(X_test))
    np.save(os.path.join(OUT_DIR, "Y_test.npy"), norm(Y_test))

    meta = {
        "csv_path": CSV_PATH,
        "L": L,
        "H": H,
        "train_ratio": TRAIN_RATIO,
        "val_ratio": VAL_RATIO,
        "test_ratio": TEST_RATIO,
        "mu": mu,
        "sigma": sigma,
        "n_samples_raw": int(len(temp)),
        "n_windows": int(n),
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_test": int(len(X_test))
    }

    with open(os.path.join(OUT_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("Saved supervised dataset to:", OUT_DIR)
    print("Train/Val/Test:", len(X_train), len(X_val), len(X_test))


if __name__ == "__main__":
    main()
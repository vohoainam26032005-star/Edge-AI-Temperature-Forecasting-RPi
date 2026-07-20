import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

CSV_PATH = "temperature_dataset/raw/temperature_log.csv"
DATA_DIR = "ts_supervised"

META = json.load(open(os.path.join(DATA_DIR, "meta.json"), "r", encoding="utf-8"))

MU = META["mu"]
SIGMA = META["sigma"]
L, H = META["L"], META["H"]

MODEL_PATH = "models/lstm_best.keras"

HISTORY_TO_PLOT = 60


def norm(x):
    return (x - MU) / (SIGMA + 1e-6)


def denorm(x):
    return x * SIGMA + MU


def main():

    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    df = pd.read_csv(CSV_PATH, usecols=["timestamp", "temperature_c"])

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    df = df.dropna(subset=["temperature_c"])

    temp = df["temperature_c"].astype(np.float32).to_numpy()

    if len(temp) < L:
        raise ValueError("Khong du du lieu de tao window L")

    # last window
    x = temp[-L:]

    x_n = norm(x)[None, :, None]

    print("Input shape:", x_n.shape)

    model = tf.keras.models.load_model(MODEL_PATH)

    y_n = model.predict(x_n, verbose=0)[0]

    y = denorm(y_n)

    last_time = df["timestamp"].iloc[-1]

    print("Last timestamp:", last_time)
    print("Last temperature:", float(temp[-1]))

    print("\nForecast next H steps:")
    for i, v in enumerate(y, start=1):
        print(i, float(v))

    os.makedirs("outputs", exist_ok=True)

    # save forecast
    forecast = pd.DataFrame({
        "step": np.arange(1, H+1),
        "forecast_temp_c": y
    })

    forecast.to_csv("outputs/latest_forecast.csv", index=False)

    print("\nSaved forecast to outputs/latest_forecast.csv")

    # ===== Plot forecast =====

    past = x[-HISTORY_TO_PLOT:]

    plt.figure(figsize=(12,5))

    plt.plot(
        range(HISTORY_TO_PLOT),
        past,
        label="past",
        color="gray"
    )

    plt.plot(
        range(HISTORY_TO_PLOT, HISTORY_TO_PLOT+H),
        y,
        marker="o",
        label="forecast"
    )

    plt.axvline(
        HISTORY_TO_PLOT,
        linestyle="--",
        color="black"
    )

    plt.xlabel("Time step")
    plt.ylabel("Temperature (°C)")

    plt.title("Latest temperature forecast")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        "outputs/latest_forecast_plot.png",
        dpi=150
    )

    plt.close()

    print("Saved forecast plot to outputs/latest_forecast_plot.png")


if __name__ == "__main__":
    main()
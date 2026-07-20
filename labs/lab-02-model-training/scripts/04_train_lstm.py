import os
import json
import numpy as np
import tensorflow as tf
import random

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
random.seed(SEED)

DATA_DIR = "ts_supervised"

META = json.load(open(os.path.join(DATA_DIR, "meta.json"), "r"))

L, H = META["L"], META["H"]

X_train = np.load(os.path.join(DATA_DIR, "X_train.npy")).astype(np.float32)
Y_train = np.load(os.path.join(DATA_DIR, "Y_train.npy")).astype(np.float32)

X_val = np.load(os.path.join(DATA_DIR, "X_val.npy")).astype(np.float32)
Y_val = np.load(os.path.join(DATA_DIR, "Y_val.npy")).astype(np.float32)

print("X_train:", X_train.shape)
print("Y_train:", Y_train.shape)

print("X_val:", X_val.shape)
print("Y_val:", Y_val.shape)

X_train = X_train[..., None]
X_val = X_val[..., None]

inputs = tf.keras.Input(shape=(L, 1))

x = tf.keras.layers.LSTM(128, return_sequences=True)(inputs)
x = tf.keras.layers.Dropout(0.2)(x)

x = tf.keras.layers.LSTM(64)(x)
x = tf.keras.layers.Dropout(0.2)(x)

x = tf.keras.layers.Dense(64, activation="relu")(x)

outputs = tf.keras.layers.Dense(H)(x)

model = tf.keras.Model(inputs, outputs, name="LSTM_Forecast")

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="mse",
    metrics=[tf.keras.metrics.MeanAbsoluteError(name="mae")]
)

model.summary()

os.makedirs("models", exist_ok=True)

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        "models/lstm_best.keras",
        monitor="val_mae",
        mode="min",
        save_best_only=True
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_mae",
        mode="min",
        patience=8,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_mae",
        factor=0.5,
        patience=3,
        min_lr=1e-5
    )
]

history = model.fit(

    X_train,
    Y_train,

    validation_data=(X_val, Y_val),

    epochs=50,

    batch_size=32,

    callbacks=callbacks,

    verbose=1
)

model.save("models/lstm_final.keras")

print("Saved to models/")    
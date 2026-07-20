import tensorflow as tf

MODEL_PATH = "models/cnn_best.keras"  

def main():
    model = tf.keras.models.load_model(MODEL_PATH)
    model.summary()
    print("Params:", model.count_params())

    # kiểm tra input/output signature
    try:
        in_shape = model.inputs[0].shape
        out_shape = model.outputs[0].shape
        print("Input shape:", in_shape)
        print("Output shape:", out_shape)
    except Exception as e:
        print("Cannot read io shapes:", e)

if __name__ == "__main__":
    main()

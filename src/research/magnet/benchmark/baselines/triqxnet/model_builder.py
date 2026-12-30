import tensorflow as tf
from tensorflow.keras import layers, models

from .dataset_builder import TIMESTEPS
from .feature_preprocessor import XCOLS
from .label_processor import YCOLS
from .quantum_layer import N_QUBITS, build_quantum_layer


def build_model() -> tf.keras.Model:

    tf.keras.backend.set_floatx("float64")
    tf.keras.backend.clear_session()

    qlayer_1 = build_quantum_layer("QuantumLayer1")
    qlayer_2 = build_quantum_layer("QuantumLayer2")
    qlayer_3 = build_quantum_layer("QuantumLayer3")

    inputs = layers.Input(shape=(TIMESTEPS, len(XCOLS)))

    model1 = layers.TimeDistributed(layers.Dense(32, activation="relu"))(inputs)
    model1 = layers.Conv1D(32, 12, activation="relu", padding="same")(model1)
    model1 = layers.Conv1D(32, 12, activation="relu", padding="same")(model1)
    model1 = layers.MaxPool1D(2)(model1)
    model1 = layers.Conv1D(32, 16, activation="relu", padding="same")(model1)
    model1 = layers.Conv1D(32, 16, activation="relu", padding="same")(model1)
    model1 = layers.MaxPool1D(2)(model1)
    model1 = layers.TimeDistributed(layers.Dense(32, activation="relu"))(model1)
    model1 = layers.Dropout(0.3)(model1)
    model1 = layers.Dense(256, activation="relu")(model1)
    model1 = layers.Flatten()(model1)

    model3 = layers.TimeDistributed(layers.Dense(32, activation="relu"))(inputs)
    model3 = layers.Conv1D(32, 12, activation="relu", padding="same")(model3)
    model3 = layers.Conv1D(32, 12, activation="relu", padding="same")(model3)
    model3 = layers.MaxPool1D(2)(model3)
    model3 = layers.Conv1D(32, 16, activation="relu", padding="same")(model3)
    model3 = layers.Bidirectional(layers.LSTM(32, return_sequences=True))(model3)
    model3 = layers.TimeDistributed(layers.Dense(32, activation="relu"))(model3)
    model3 = layers.Dropout(0.3)(model3)
    model3 = layers.Dense(256, activation="relu")(model3)
    model3 = layers.Flatten()(model3)

    model4 = layers.TimeDistributed(layers.Dense(32, activation="relu"))(inputs)
    model4 = layers.Flatten()(model4)
    model4 = layers.Dense((2 ** N_QUBITS) * 3)(model4)
    x_1, x_2, x_3 = tf.split(model4, 3, axis=1)
    x_1 = qlayer_1(x_1)
    x_2 = qlayer_2(x_2)
    x_3 = qlayer_3(x_3)
    model4 = tf.concat([x_1, x_2, x_3], axis=1)
    model4 = layers.Dense(256)(model4)
    model4 = layers.Dense(32)(model4)
    model4 = layers.Flatten()(model4)

    concatenated = layers.Concatenate()([model1, model3, model4])
    outputs = layers.Dense(len(YCOLS))(concatenated)

    return models.Model(inputs=inputs, outputs=outputs)

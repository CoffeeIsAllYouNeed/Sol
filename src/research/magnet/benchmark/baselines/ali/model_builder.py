import tensorflow as tf
from tensorflow.keras.layers import GRU, LSTM, Bidirectional, Dense, Flatten, Input

from .dataset_builder import TIMESTEPS
from .feature_preprocessor import XCOLS

MODEL_CONFIG = {"n_epochs": 30, "n_neurons": 192 * 2, "dropout": 0.0, "stateful": False}
LEARNING_RATE = 0.0001


def build_model() -> tf.keras.Model:

    input1 = Input(shape=(TIMESTEPS, len(XCOLS)), name="x1")
    lstm1 = Bidirectional(LSTM(
        MODEL_CONFIG["n_neurons"],
        stateful=MODEL_CONFIG["stateful"],
        dropout=MODEL_CONFIG["dropout"],
        return_sequences=True,
    ))(input1)
    gru1 = Bidirectional(GRU(
        MODEL_CONFIG["n_neurons"] * 3,
        stateful=MODEL_CONFIG["stateful"],
        dropout=0.0,
        return_sequences=True,
    ))(lstm1)

    gaverage = Flatten()(gru1)
    dense1 = Dense(96)(gaverage)
    dense1 = Dense(128)(dense1)
    dense1 = Dense(64)(dense1)
    dense = Dense(2)(dense1)

    model = tf.keras.models.Model(inputs=input1, outputs=dense)
    model.compile(loss="mean_squared_error", optimizer=tf.keras.optimizers.Adam(LEARNING_RATE))
    return model

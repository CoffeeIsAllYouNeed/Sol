import tensorflow as tf

from .data_generator import WINDOW
from .feature_processor import MODEL_COLS


def build_model() -> tf.keras.Model:

    inputs = tf.keras.layers.Input((WINDOW, len(MODEL_COLS)))
    conv1 = tf.keras.layers.Conv1D(50, kernel_size=6, strides=3, activation="relu")(inputs)
    trim1 = tf.keras.layers.Cropping1D((5, 0))(conv1)
    conv2 = tf.keras.layers.Conv1D(50, kernel_size=6, strides=3, activation="relu")(trim1)
    trim2 = tf.keras.layers.Cropping1D((1, 0))(conv2)
    conv3 = tf.keras.layers.Conv1D(30, kernel_size=6, strides=3, activation="relu")(trim2)
    trim3 = tf.keras.layers.Cropping1D((5, 0))(conv3)
    conv4 = tf.keras.layers.Conv1D(30, kernel_size=6, strides=3, activation="relu")(trim3)
    conv5 = tf.keras.layers.Conv1D(30, kernel_size=9, strides=9, activation="relu")(conv4)
    comb1 = tf.keras.layers.Concatenate(axis=2)(
        [
            conv5,
            tf.keras.layers.Cropping1D((334, 0))(conv1),
            tf.keras.layers.Cropping1D((108, 0))(conv2),
            tf.keras.layers.Cropping1D((34, 0))(conv3),
            tf.keras.layers.Cropping1D((8, 0))(conv4),
        ]
    )
    dense = tf.keras.layers.Dense(50, activation="relu")(comb1)
    output = tf.keras.layers.Flatten()(tf.keras.layers.Dense(1)(dense))
    return tf.keras.Model(inputs, output)

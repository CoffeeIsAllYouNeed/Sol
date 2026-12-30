from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow.keras.backend as K
from tensorflow.keras import optimizers

from .dataset_builder import BATCH_SIZE, timeseries_dataset_from_df
from .lr_backtracker import ReduceLRBacktrack
from .model_builder import build_model

NUMPY_SEED = 2020
TENSORFLOW_SEED = 2021
EPOCHS = 100
LEARNING_RATE = 1e-3


def RMSE(y_true, y_pred):
    return K.sqrt(K.mean(K.square(y_pred - y_true)))


def train_model(
        train: pd.DataFrame,
        val: pd.DataFrame,
        model_path: str | Path,
        seed: int | None = None
    ) -> tf.keras.Model:

    np.random.seed(NUMPY_SEED if seed is None else seed)
    tf.random.set_seed(TENSORFLOW_SEED if seed is None else seed)

    model_path = str(model_path)
    train_ds = timeseries_dataset_from_df(train, BATCH_SIZE)
    val_ds = timeseries_dataset_from_df(val, BATCH_SIZE)
    model = build_model()

    lr_reducer = ReduceLRBacktrack(
        best_path=model_path, monitor="val_loss", factor=0.5, patience=5, min_lr=1e-10, mode="min")
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        model_path, save_weights_only=True, save_best_only=True, monitor="val_loss", mode="min", verbose=0)

    model.compile(loss=RMSE, optimizer=optimizers.Adam(learning_rate=LEARNING_RATE))
    model.fit(
        train_ds,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        callbacks=[checkpoint, lr_reducer],
        validation_data=val_ds,
    )

    model.load_weights(model_path)
    return model

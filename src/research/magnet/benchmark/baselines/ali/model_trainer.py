from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from .dataset_builder import BATCH_SIZE, timeseries_dataset_from_df
from .model_builder import MODEL_CONFIG, build_model

NUMPY_SEED = 2020
TENSORFLOW_SEED = 2021


def train_model(
        train: pd.DataFrame,
        val: pd.DataFrame,
        checkpoint_path: str | Path,
        seed: int | None = None
    ) -> tf.keras.Model:

    np.random.seed(NUMPY_SEED if seed is None else seed)
    tf.random.set_seed(TENSORFLOW_SEED if seed is None else seed)

    train_ds = timeseries_dataset_from_df(train, BATCH_SIZE)
    val_ds = timeseries_dataset_from_df(val, BATCH_SIZE)
    model = build_model()

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        str(checkpoint_path), save_weights_only=True, save_best_only=True, monitor="val_loss", mode="min")
    lr_reducer = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.3, patience=4, min_lr=1e-10, mode="min")

    model.fit(
        train_ds,
        batch_size=BATCH_SIZE,
        epochs=MODEL_CONFIG["n_epochs"],
        verbose=2,
        callbacks=[checkpoint, lr_reducer],
        shuffle=False,
        validation_data=val_ds,
    )

    model.load_weights(str(checkpoint_path))
    return model

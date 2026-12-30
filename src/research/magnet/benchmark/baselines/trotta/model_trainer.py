import numpy as np
import pandas as pd
import tensorflow as tf

from .data_generator import WINDOW, DataGen
from .feature_processor import MODEL_COLS
from .model_builder import build_model

EPOCHS = 2
LEARNING_RATE = 0.00025
BATCH_SIZE = 32
NUM_SLICES = 5
NUMPY_SEED = 4


def train_models(
        solar: pd.DataFrame,
        tune_end: pd.Timedelta,
        seed: int | None = None
    ) -> list[tf.keras.Model]:

    if seed is not None:
        tf.random.set_seed(seed)

    model = build_model()
    initial_weights = model.get_weights()

    valid_bool = solar.index % 6 == 0
    solar["month"] = solar["month"].astype(int)
    tune_bool = solar["timedelta"] < tune_end + pd.Timedelta(hours=1)
    valid_ind = solar.loc[valid_bool].index.values[24 * 7:]
    valid_ind = np.intersect1d(valid_ind, solar.loc[tune_bool].index.values)
    non_exclude_ind = solar.loc[~solar["train_exclude"].astype(bool)].index.values

    np.random.seed(NUMPY_SEED if seed is None else seed)
    train_months = np.sort(solar.loc[tune_bool, "month"].unique())
    np.random.shuffle(train_months)

    x = solar[MODEL_COLS].values
    y = solar["dst_interp"].ffill().values.flatten()
    models = []

    for cv_slice in range(NUM_SLICES):
        size = len(train_months) // NUM_SLICES
        leave_out_months = train_months[cv_slice * size:(cv_slice + 1) * size]
        leave_out_months_ind = solar.loc[valid_bool & solar["month"].isin(leave_out_months)].index.values
        curr_months_ind = solar.loc[valid_bool & (~solar["month"].isin(leave_out_months))].index.values
        train_ind = np.intersect1d(np.intersect1d(valid_ind, curr_months_ind), non_exclude_ind)
        test_ind = np.intersect1d(valid_ind, leave_out_months_ind)

        train_gen = DataGen(x, y, BATCH_SIZE, train_ind, WINDOW)
        test_gen = DataGen(x, y, BATCH_SIZE, test_ind, WINDOW)

        tf.keras.backend.clear_session()
        model = build_model()
        model.compile(
            loss=tf.keras.losses.MeanSquaredError(),
            optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
            metrics=[tf.keras.metrics.RootMeanSquaredError()],
        )
        model.set_weights(initial_weights)
        model.fit(train_gen, validation_data=test_gen, epochs=EPOCHS, verbose=2)
        models.append(model)

    return models

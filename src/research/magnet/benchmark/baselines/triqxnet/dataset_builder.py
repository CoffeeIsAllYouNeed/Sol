import pandas as pd
import tensorflow as tf

from .feature_preprocessor import XCOLS
from .label_processor import YCOLS

TIMESTEPS = 128
BATCH_SIZE = 768


def timeseries_dataset_from_df(
        df: pd.DataFrame,
        batch_size: int = BATCH_SIZE
    ) -> tf.data.Dataset:

    dataset = None

    for _, period_df in df.groupby("period"):
        inputs = period_df[XCOLS][:-TIMESTEPS]
        outputs = period_df[YCOLS][TIMESTEPS:]

        period_ds = tf.keras.utils.timeseries_dataset_from_array(
            inputs,
            outputs,
            TIMESTEPS,
            batch_size=batch_size,
            shuffle=True,
        )

        dataset = period_ds if dataset is None else dataset.concatenate(period_ds)

    return dataset

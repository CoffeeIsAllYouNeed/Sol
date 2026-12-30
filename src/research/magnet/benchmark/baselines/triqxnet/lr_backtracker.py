import logging

import tensorflow as tf


class ReduceLRBacktrack(tf.keras.callbacks.ReduceLROnPlateau):
    def __init__(self, best_path, *args, **kwargs):
        super(ReduceLRBacktrack, self).__init__(*args, **kwargs)
        self.best_path = best_path

    def on_epoch_end(self, epoch, logs=None):
        current = logs.get(self.monitor)
        if current is None:
            logging.warning("Reduce LR on plateau conditioned on metric `%s` "
                            "which is not available. Available metrics are: %s",
                            self.monitor, ",".join(list(logs.keys())))
        if not self.monitor_op(current, self.best):
            if not self.in_cooldown():
                if self.wait + 1 >= self.patience:
                    self.model.load_weights(self.best_path)

        super().on_epoch_end(epoch, logs)

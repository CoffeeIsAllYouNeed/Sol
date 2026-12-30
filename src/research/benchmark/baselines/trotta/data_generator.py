import numpy as np
import tensorflow as tf

WINDOW = 24 * 6 * 7


class DataGen(tf.keras.utils.Sequence):
    def __init__(self, x, y, batch_size, valid_inds, length, shuffle=True):
        self.x = x
        self.y = y
        self.length = length
        self.batch_size = batch_size
        self.valid_inds = np.copy(valid_inds)
        self.shuffle = shuffle
        if self.shuffle:
            np.random.shuffle(self.valid_inds)

    def __get_y__(self):
        return self.y[self.valid_inds]

    def __len__(self):
        return int(np.ceil(len(self.valid_inds) / self.batch_size))

    def __getitem__(self, idx):
        if (idx < self.__len__() - 1) or (len(self.valid_inds) % self.batch_size == 0):
            num_samples = self.batch_size
        else:
            num_samples = len(self.valid_inds) % self.batch_size
        x = np.zeros((num_samples, self.length, self.x.shape[1]))
        y = np.zeros((num_samples,))
        end_indexes = self.valid_inds[idx * self.batch_size:(idx + 1) * self.batch_size]
        for n, i in enumerate(end_indexes):
            x[n] = self.x[i - WINDOW + 1:i + 1, :]
            y[n] = self.y[i]
        return x, y

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.valid_inds)

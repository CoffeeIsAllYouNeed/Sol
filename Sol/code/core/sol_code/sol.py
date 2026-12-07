import numpy as np
from scipy.signal import lfilter


class Sol:
    def __init__(self, i1: float, i2: float, tau: float, d_th: float):
        self.i1, self.i2, self.tau, self.d_th = i1, i2, tau, d_th

    def fit(self, X):
        v, bz, bt, th = X["speed"], X["bz_gsm"], X["bt"], X["theta_gsm"]
        self.s1_max = float((v**2 * (-bz).clip(0)).max()) or 1.0
        self.s2_max = float((v**4 * (bt * np.sin(np.radians(th))) ** 2).max())
        self.s2_max = self.s2_max or 1.0
        return self

    def predict(self, X):
        return ((d := lfilter([1.0], [1.0, -np.exp(-1 / self.tau)], (
            self.i1 * X["speed"] ** 2 * (-X["bz_gsm"]).clip(0) / self.s1_max
            + self.i2 * X["speed"] ** 4
            * (X["bt"] * np.sin(np.radians(X["theta_gsm"]))) ** 2
            / self.s2_max
        ))) >= self.d_th).astype(int), d

import numpy as np
from scipy.signal import lfilter

PARAMS_24H = dict(tau=18.6957, a=0.6129, b=2.9627, s_th=1.2588)
STORM_DST = -50


def driving_terms(speed, bz, bt, theta_deg):
    speed = np.asarray(speed, float)
    bz = np.asarray(bz, float)
    bt = np.asarray(bt, float)
    b_s = np.where(bz < 0, -bz, 0.0)
    theta = np.radians(np.asarray(theta_deg, float))
    return speed * b_s, speed * bt**2 * np.sin(theta) ** 2


def scaled_terms(df, ey_max, eps_max):
    e, c = driving_terms(df["speed"], df["bz_gsm"], df["bt"], df["theta_gsm"])
    return e / ey_max, c / eps_max


def segments(groups, n):
    groups = np.asarray(groups) if groups is not None else np.zeros(n)
    cuts = np.flatnonzero(groups[1:] != groups[:-1]) + 1
    bounds = np.r_[0, cuts, n]
    return list(zip(bounds[:-1], bounds[1:]))


class SolAlgorithm:
    def __init__(self, tau, a, b, s_th):
        self.tau, self.a, self.b, self.s_th = tau, a, b, s_th

    def state(self, e_y, eps_c, groups=None):
        energy = self.a * np.asarray(e_y) + self.b * np.asarray(eps_c)
        alpha = np.exp(-1.0 / self.tau)
        s = np.empty(len(energy))
        for lo, hi in segments(groups, len(energy)):
            s[lo:hi] = lfilter([1.0], [1.0, -alpha], energy[lo:hi])
        return s

    def predict(self, e_y, eps_c, groups=None):
        return (self.state(e_y, eps_c, groups) >= self.s_th).astype(int)

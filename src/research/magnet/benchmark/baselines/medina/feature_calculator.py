from collections import defaultdict
from itertools import groupby

import numpy as np
import pandas as pd
from scipy.stats import linregress

MEAN_STD_PERIODS = [1 * 60, 5 * 60, 10 * 60, 48 * 60]
LIN_PERIODS = [48 * 60]
OUTLIER_PERIODS = [48 * 60]
FOURIER_PERIODS = [72 * 60]


def join_multiple_dict(dict_values):
    output = {}
    for name, value in dict_values.items():
        if isinstance(value, dict):
            value = join_multiple_dict(value)
            sub_dict = {f"{name}__{subname}": subvalue for subname, subvalue in value.items()}
            output.update(sub_dict)
        else:
            output[name] = value
    return output


def consecutive_count(sequence):
    output = [sum(seq) for value, seq in groupby(sequence) if value == 1]
    if len(output) == 0:
        output.append(0)
    return output


def calculate_linreg_features(values, attrs=["slope", "intercept"]):
    linreg = linregress(np.arange(len(values)), values)
    return {attr: getattr(linreg, attr) for attr in attrs}


def calculate_dx_features(values):
    output = {}
    difference = (values - np.roll(values, 1))[1:]
    non_zero = np.nonzero(values[:-1])
    output["cid_ce"] = np.sqrt(np.nanmean(np.square(difference)))
    output["change_rate"] = np.nanmean(difference[non_zero] / values[:-1][non_zero])
    return output


def compute_fourier_stats(values):
    rfft = np.fft.rfft(values)
    psd = np.real(rfft * np.conj(rfft)) / (len(values) ** 2)
    real_rfft = np.real(rfft) / len(values)
    imag_rfft = np.imag(rfft) / len(values)
    return {"rfft_real_mean": real_rfft.mean(),
            "rfft_real_std": real_rfft.std(),
            "power_spectrum_mean": psd.mean(),
            "power_spectrum_q0.1": np.quantile(psd, 0.1),
            "power_spectrum_q0.5": np.quantile(psd, 0.5),
            "power_spectrum_q0.9": np.quantile(psd, 0.9),
            "power_spectrum_std": psd.std(),
            "rfft_imag_mean": imag_rfft.mean(),
            "rfft_imag_std": imag_rfft.std()}


def time_iter(data, periods):
    for period in periods:
        yield period, data.iloc[-period:]


def point_in_range(values, mean, std, p=1.96):
    points_in_range = (np.abs(values - mean) <= p * std)
    max_consecutive = max(consecutive_count(points_in_range))
    max_consecutive /= len(points_in_range)
    return {"consecutive_in_range": max_consecutive}


def _calculate_features(values, compute_abs_lin=False):
    feature_dict = defaultdict(dict)
    imputed_values = values.ffill().bfill()
    non_nan_values = values.dropna()
    if len(non_nan_values) == 0:
        return feature_dict

    for hours, last_n_values in time_iter(values, MEAN_STD_PERIODS):
        mean_std = last_n_values.agg(("mean", "std")).to_dict()
        feature_dict[f"{hours // 60}h"].update(mean_std)

    for hours, last_n_values in time_iter(values, LIN_PERIODS):
        last_n_values = last_n_values.dropna()
        if len(last_n_values) < 1:
            continue
        linear_properties = calculate_linreg_features(last_n_values)
        feature_dict[f"{hours // 60}h"].update(linear_properties)
        if compute_abs_lin:
            abs_last_n_values = last_n_values.abs()
            abs_linear_properties = calculate_linreg_features(abs_last_n_values)
            feature_dict[f"{hours // 60}h"]["abs"] = abs_linear_properties

    for hours, last_n_values in time_iter(values, OUTLIER_PERIODS):
        last_n_values = last_n_values.to_numpy()
        dx_features = calculate_dx_features(last_n_values)
        pin_range = point_in_range(last_n_values, mean=feature_dict["48h"]["mean"], std=feature_dict["48h"]["std"])
        feature_dict[f"{hours // 60}h"].update(dx_features)
        feature_dict[f"{hours // 60}h"].update(pin_range)

    for hours, last_n_values in time_iter(imputed_values, FOURIER_PERIODS):
        last_n_values = last_n_values.to_numpy()
        fourier_features = compute_fourier_stats(last_n_values)
        feature_dict[f"{hours // 60}h"].update(fourier_features)

    return feature_dict


def calculate_features(data, timestep=np.nan):
    features = defaultdict(dict)
    features["timedelta"] = timestep
    for feature, values in data.items():
        is_coor = feature.startswith(("bx_", "by_", "bz_"))
        features[feature] = _calculate_features(values, is_coor)
    return join_multiple_dict(features)

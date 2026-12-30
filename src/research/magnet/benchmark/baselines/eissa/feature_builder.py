import pandas as pd

SOLAR_WIND_FEATURES = [
    "bt", "temperature", "speed", "density",
    "bx_gse", "by_gse", "bz_gse", "bx_gsm", "by_gsm", "bz_gsm",
    "theta_gse", "phi_gse", "theta_gsm", "phi_gsm"
]
SATELLITE_FEATURES = ["gse_x_ace", "gse_y_ace", "gse_z_ace"]
YCOLS = ["t0", "t1"]


class Dataset:
    def __init__(self, dst, sunspots, solar_wind, satellites=None):
        self.dst = dst
        self.sunspots = sunspots
        self.solar_wind = solar_wind
        if satellites is not None:
            self.satellites = satellites[SATELLITE_FEATURES]
        else:
            self.satellites = None
        self.YCOLS = YCOLS
        self.SOLAR_WIND_FEATURES = SOLAR_WIND_FEATURES

    def impute_features(self, feature_df):
        feature_df.smoothed_ssn = feature_df.smoothed_ssn.ffill()
        if self.satellites is not None:
            for col in self.satellites.columns:
                feature_df[col] = feature_df[col].ffill()
        feature_df = feature_df.interpolate()
        return feature_df

    def aggregate_hourly(self, aggs=["mean", "std", "median", "min", "max"]):
        agged = self.solar_wind.groupby(
            ["period", self.solar_wind.index.get_level_values(1).floor("h")]).agg(aggs)
        agged.columns = ["_".join(x) for x in agged.columns]
        first = self.solar_wind.iloc[::60].copy()
        first.reset_index(inplace=True)
        last = self.solar_wind.iloc[59::60].copy()
        last.reset_index(inplace=True)
        last[["period", "timedelta"]] = first[["period", "timedelta"]]
        first.set_index(["period", "timedelta"], inplace=True)
        last.set_index(["period", "timedelta"], inplace=True)
        grad = (last - first) / 60
        first.columns = [c + "_First" for c in first.columns]
        last.columns = [c + "_Last" for c in last.columns]
        grad.columns = [c + "_Grad" for c in grad.columns]
        agged[first.columns] = first
        agged[last.columns] = last
        agged[grad.columns] = grad
        return agged

    def preprocess_features(self, subset=None):
        if subset:
            self.solar_wind = self.solar_wind[subset]
        hourly_features = self.aggregate_hourly().join(self.sunspots)
        if self.satellites is not None:
            hourly_features = hourly_features.join(self.satellites)
        self.data = self.impute_features(hourly_features)

    def process_labels(self):
        y = self.dst.copy()
        y.dst = y.groupby("period").dst.shift(-1).fillna(y.dst.mean())
        y["t1"] = y.groupby("period").dst.shift(-2).fillna(y.dst.mean())
        y.columns = self.YCOLS
        return y

    def prepare(self):
        self.preprocess_features(self.SOLAR_WIND_FEATURES)
        self.XCOLS = self.data.columns.tolist()
        labels = self.process_labels()
        self.data = labels.join(self.data)
        self.XCOLS = self.data.columns.tolist()[2:]

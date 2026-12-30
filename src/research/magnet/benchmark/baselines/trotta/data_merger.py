import pandas as pd


def merge_data(
        solar_wind: pd.DataFrame,
        sunspots: pd.DataFrame,
        dst: pd.DataFrame
    ) -> pd.DataFrame:

    solar = solar_wind.reset_index()
    sunspots = sunspots.reset_index().sort_values(["period", "timedelta"])
    sunspots["month"] = list(range(len(sunspots)))
    sunspots["month"] = sunspots["month"].astype(int)

    solar["days"] = solar["timedelta"].dt.days
    sunspots["days"] = sunspots["timedelta"].dt.days
    solar = pd.merge(solar, sunspots[["period", "days", "smoothed_ssn", "month"]], "left", ["period", "days"])
    solar.drop(columns="days", inplace=True)

    solar = pd.merge(solar, dst.reset_index(), "left", ["period", "timedelta"])
    solar.sort_values(["period", "timedelta"], inplace=True)
    solar.reset_index(drop=True, inplace=True)

    return solar

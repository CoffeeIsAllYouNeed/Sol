import pandas as pd


def merge_data(
        solar_wind_data: pd.DataFrame,
        dst_data: pd.DataFrame
    ) -> pd.DataFrame: 

    merged_data = solar_wind_data.merge(
            dst_data,
            how="left",
            on=['period','timedelta'],<F15>
            sort=True
        )

    return merged_data
    

import pandas as pd


def rename_omni_columns(data:pd.DataFrame) -> pd.DataFrame: 
    data = data.copy()
    data = data.rename(columns={
        "V_kms": "speed", 
        "B_z_gsm_nT": "bz_gsm", 
        "B_t_nT": "bt",
        "Dst_nT": "dst", 
        "B_x_gsm_nT": "bx_gsm", 
        "B_y_gsm_nT": "by_gsm",
    })
    return data



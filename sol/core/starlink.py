from pathlib import Path

import pandas as pd

from .data import add_labels, add_split, scaling_constants
from .metrics import episodes, metrics_table, scores
from .plots import storm_figure
from .sol import scaled_terms

HORIZON = 24
LAUNCH = pd.Timestamp("2022-02-03 18:13")


def horizon_frame(base, horizon=HORIZON):
    df = add_split(add_labels(base.copy(), horizon=horizon))
    ey_max, eps_max = scaling_constants(df)
    return df, ey_max, eps_max


def episode_table(d):
    rows = []
    for k, (a, b) in enumerate(episodes(d["storm"].to_numpy()), 1):
        seg = slice(a, b + 1)
        rows.append(
            {
                "Episode": k,
                "Storm start (UTC)": f"{d['time_forecast'][a]:%d %b %Y %H:%M}",
                "Storm end (UTC)": f"{d['time_forecast'][b]:%d %b %Y %H:%M}",
                "Storm hours": b - a + 1,
                "Minimum Dst (nT)": int(d["dst_target"][seg].min()),
                "Hours forecast 24 h ahead": int(d["alert"][seg].sum()),
            }
        )
    return pd.DataFrame(rows)


def run(df, sol, ey_max, eps_max, out_dir, horizon=HORIZON):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d = add_labels(df.copy(), horizon=horizon, group=None)
    e_y, eps_c = scaled_terms(d, ey_max, eps_max)
    d["S"] = sol.state(e_y, eps_c)
    d["alert"] = (d["S"] >= sol.s_th).astype(int)
    d = d.iloc[:-horizon].reset_index(drop=True)
    d["time_forecast"] = d["time_utc"] + pd.Timedelta(hours=horizon)
    st = scores(d["storm"], d["alert"])
    ep = episode_table(d)
    storm_figure(
        df["time_utc"],
        df,
        d["time_utc"],
        d["time_forecast"],
        d,
        sol.s_th,
        st,
        pd.Timedelta(minutes=30),
        "Time (UTC), 31 January to 7 February 2022",
        out / "starlink_24h",
        state_at_target=True,
        horizon=horizon,
        launch=LAUNCH,
        dates=True,
    )
    metrics = metrics_table(st)
    metrics.to_csv(out / "metrics_24h.csv", index=False)
    ep.to_csv(out / "episodes_24h.csv", index=False)
    d.to_csv(out / "hourly_24h.csv", index=False, float_format="%.4f")
    return metrics, ep, d

from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import episodes, scores
from .plots import storm_figure

BEFORE_H, AFTER_H = 72, 96


def episode_table(df):
    rows = []
    for period, g in df[~df["train"]].groupby("period"):
        ix = g.index.to_numpy()
        for a, b in episodes(g["storm"].to_numpy(), g["hours"].to_numpy()):
            seg = df.loc[slice(ix[a], ix[b])]
            rows.append(
                {
                    "Period": period,
                    "Start (h)": int(seg["hours"].iloc[0] + 1),
                    "End (h)": int(seg["hours"].iloc[-1] + 1),
                    "Storm hours": len(seg),
                    "Minimum Dst (nT)": int(seg["dst_target"].min()),
                    "Hours forecast": int(seg["alert"].sum()),
                    "_a": ix[a],
                    "_b": ix[b],
                }
            )
    out = pd.DataFrame(rows).sort_values("Minimum Dst (nT)")
    return out.reset_index(drop=True)


def window(df, ep):
    g = df[(df["period"] == ep["Period"]) & (~df["train"])]
    h0 = df.loc[ep["_a"], "hours"] - BEFORE_H
    h1 = df.loc[ep["_b"], "hours"] + AFTER_H
    return g[(g["hours"] >= h0) & (g["hours"] <= h1)].reset_index(drop=True)


def figure(w, s_th, stats, period, path):
    day0 = np.floor(w["hours"].iloc[0] / 24.0)
    x = (w["hours"] / 24.0 - day0).to_numpy()
    xlabel = (
        f"Time (days), MagNet period {period}, held-out portion "
        f"(day 0 = day {int(day0)} of the period)"
    )
    return storm_figure(
        x, w, x, x + 1 / 24.0, w, s_th, stats, 0.5 / 24.0, xlabel, path
    )


def run(data, sol, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = data.frame.copy()
    df["S"] = sol.state(data.e_y, data.eps_c, data.period)
    df["alert"] = (df["S"] >= sol.s_th).astype(int)
    held = df[~df["train"]]
    eps = episode_table(df)
    picks = [("strongest", eps.iloc[0])]
    for period in sorted(eps["Period"].unique()):
        e = eps[eps["Period"] == period].iloc[0]
        if e["_a"] != eps.iloc[0]["_a"]:
            picks.append((f"strongest_{period}", e))
    rows = [
        dict(
            Scope="Whole held-out portion",
            **scores(held["storm"], held["alert"]),
        )
    ]
    for name, ep in picks:
        w = window(df, ep)
        st = scores(w["storm"], w["alert"])
        figure(w, sol.s_th, st, ep["Period"], out / f"magnet_storm_{name}")
        w.drop(columns=["timedelta"]).to_csv(
            out / f"hourly_{name}.csv", index=False, float_format="%.4f"
        )
        rows.append(dict(Scope=f"Storm window ({name})", **st))
    metrics = pd.DataFrame(rows)
    table = eps.drop(columns=["_a", "_b"])
    metrics.to_csv(out / "metrics_table.csv", index=False, float_format="%.4f")
    table.to_csv(out / "heldout_storm_episodes.csv", index=False)
    return metrics, table

"""Create reproducible schema-compatible development fixtures in tmp/synth."""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
SYNTH = PROJECT / "tmp" / "synth"
FEATURE_LIST = PROJECT.parents[1] / "features_ffill" / "feature_list.csv"  # <repo>/features_ffill


def make_synthetic(output=SYNTH):
    output = Path(output).resolve()
    if not output.is_relative_to(PROJECT / "tmp"):
        raise ValueError("Synthetic inputs must be written under the project's tmp directory")
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(4525)
    assets = ("AAPL", "COIN", "TGP")
    days = pd.bdate_range("2021-01-04", "2021-07-30")
    # Forty observations spread across the five time-of-day segments.
    minutes = np.r_[np.arange(8), 30 + np.arange(8), 120 + np.arange(8),
                    270 + np.arange(8), 330 + np.arange(8)]
    timestamps = (days.to_numpy()[:, None] + (570 + minutes).astype("timedelta64[m]")).ravel()
    keys = pd.DataFrame(
        [(asset, stamp) for asset in assets for stamp in timestamps
         if asset != "COIN" or stamp >= np.datetime64("2021-04-14")],
        columns=["asset", "timestamp"],
    )
    features = pd.read_csv(FEATURE_LIST)
    values = rng.normal(size=(len(keys), len(features))).astype(np.float32)
    feature_frame = pd.DataFrame(values, columns=features.feature)
    signal = values[:, 0].copy()
    features_with_noise = features.feature.iloc[1:9]
    feature_frame.loc[::17, features_with_noise] = np.nan

    asset_day = keys.timestamp.dt.normalize().groupby(keys.asset).transform(lambda s: pd.factorize(s)[0])
    for name, required_days in (("prev_22d_rv", 5), ("prev_5d_rv", 1), ("prev_day_rv", 1)):
        feature_frame[name] = np.where(asset_day >= required_days, np.exp(-5 + 0.1 * signal), np.nan).astype(np.float32)
    rv_data = {}
    for h in (5, 15, 30):
        past = np.exp(-6 + 0.25 * signal + rng.normal(0, 0.3, len(keys)))
        future = np.exp(-6 + 0.55 * signal + rng.normal(0, 0.35, len(keys)))
        feature_frame[f"rv_{h}"] = past.astype(np.float32)
        if h == 15:
            # Exercise both inner-validation and outer-validation baseline filtering in fold2.
            bad_times = pd.to_datetime(["2021-03-31 09:30", "2021-04-15 09:30"])
            bad_rv = keys.asset.eq("AAPL") & keys.timestamp.isin(bad_times)
            feature_frame.loc[bad_rv, "rv_15"] = np.nan
        rv_data[f"rv_fwd_{h}"] = future
        rv_data[f"fwd_filled_{h}"] = rng.integers(0, h + 1, len(keys))
    aux = keys.assign(trade_close=100.0, mid=100.0)
    pd.concat([aux, feature_frame, pd.DataFrame(rv_data)], axis=1).to_parquet(
        output / "features.parquet", index=False,
    )
    norm = feature_frame[features.loc[features.normalized, "feature"]].add_suffix("_z")
    norm = norm.mask(asset_day < 5, axis=0)
    pd.concat([keys, norm], axis=1).to_parquet(output / "features_norm.parquet", index=False)
    shutil.copyfile(FEATURE_LIST, output / "feature_list.csv")
    return output


if __name__ == "__main__":
    print(make_synthetic())

"""Train an XGBoost model that forecasts PM2.5 1-12 hours ahead for Delhi-NCR stations.

Reads:  data/pm25_hourly.csv, data/stations.csv   (made by fetch_data.py)
Writes: model/pm25_xgb.json, model/features.json, model/metrics.json
"""
import json
import os

import numpy as np
import pandas as pd
import xgboost as xgb

HORIZONS = [1, 3, 6, 9, 12]   # hours ahead we forecast
TEST_DAYS = 5                 # last N days are held out for honest evaluation
os.makedirs("model", exist_ok=True)


def load():
    df = pd.read_csv("data/pm25_hourly.csv")
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce").dt.floor("h")
    df = df.dropna(subset=["time", "pm25"])
    df = df[(df.pm25 >= 0) & (df.pm25 <= 1500)]          # drop impossible sensor values
    wide = df.groupby(["time", "location_id"]).pm25.mean().unstack("location_id")
    wide = wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="h"))
    wide = wide.interpolate(limit=3, limit_area="inside")  # fill only short gaps
    st = pd.read_csv("data/stations.csv")[["location_id", "lat", "lon"]]
    st = st.set_index("location_id")
    st = st.fillna(st.mean())
    return wide, st


def station_frames(wide, st):
    """One feature table per station (no targets). Shared by training and forecasting."""
    city = wide.mean(axis=1)
    local = wide.index.tz_convert("Asia/Kolkata")
    frames = []
    for sid in wide.columns:
        s = wide[sid]
        f = pd.DataFrame(index=wide.index)
        f["pm"] = s
        for lag in (1, 2, 3, 6, 12, 24):
            f[f"lag{lag}"] = s.shift(lag)
        f["roll6"] = s.rolling(6, min_periods=4).mean()
        f["roll24"] = s.rolling(24, min_periods=16).mean()
        f["std6"] = s.rolling(6, min_periods=4).std()
        f["d1"] = s - s.shift(1)
        f["d3"] = s - s.shift(3)
        f["city"] = city                      # Delhi-wide level at this hour
        f["rel_city"] = s - city              # is this station above/below the city?
        f["hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
        f["hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
        f["dow"] = local.dayofweek
        f["lat"] = st.loc[sid, "lat"] if sid in st.index else st.lat.mean()
        f["lon"] = st.loc[sid, "lon"] if sid in st.index else st.lon.mean()
        f["station"] = sid
        frames.append(f)
    return frames


def build_features(wide, st):
    frames = station_frames(wide, st)
    rows = []
    for f in frames:
        sid = f["station"].iloc[0]
        s = wide[sid]
        for h in HORIZONS:
            g = f.copy()
            g["horizon"] = h
            g["target"] = s.shift(-h)
            rows.append(g)
    data = pd.concat(rows)
    data.index.name = "time"
    data = data.reset_index()
    data = data.dropna(subset=["pm", "target", "lag24", "roll24"])
    return data


def main():
    wide, st = load()
    print(f"{wide.shape[1]} stations, {len(wide)} hours "
          f"({wide.index.min():%d %b} to {wide.index.max():%d %b})")
    data = build_features(wide, st)

    features = [c for c in data.columns if c not in ("time", "target", "station")]
    cutoff = data.time.max() - pd.Timedelta(days=TEST_DAYS)
    # leave a 12-hour gap so no training target overlaps the test period
    train = data[data.time < cutoff - pd.Timedelta(hours=12)]
    test = data[data.time >= cutoff]
    print(f"train rows: {len(train):,}   test rows: {len(test):,} (last {TEST_DAYS} days)")

    model = xgb.XGBRegressor(
        n_estimators=400, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        objective="reg:squarederror", n_jobs=-1, random_state=42,
    )
    model.fit(train[features], np.log1p(train["target"]))

    pred = np.expm1(model.predict(test[features]))
    test = test.assign(pred=pred)

    print("\nHold-out results (MAE in ug/m3, lower is better)")
    print(f"{'hours ahead':>11} {'model':>8} {'persistence':>12} {'improvement':>12}")
    metrics = {}
    for h in HORIZONS:
        t = test[test.horizon == h]
        mae_m = float(np.abs(t.pred - t.target).mean())
        mae_p = float(np.abs(t.pm - t.target).mean())   # "same as now" baseline
        gain = 100 * (mae_p - mae_m) / mae_p
        metrics[str(h)] = {"mae_model": round(mae_m, 2),
                           "mae_persistence": round(mae_p, 2),
                           "improvement_pct": round(gain, 1),
                           "n": int(len(t))}
        print(f"{h:>11} {mae_m:>8.1f} {mae_p:>12.1f} {gain:>11.1f}%")

    imp = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
    print("\nTop features:", ", ".join(f"{k} ({v:.2f})" for k, v in imp.head(6).items()))

    model.save_model("model/pm25_xgb.json")
    with open("model/features.json", "w") as fh:
        json.dump(features, fh)
    with open("model/metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)
    print("\nSaved model/pm25_xgb.json, model/features.json, model/metrics.json")


if __name__ == "__main__":
    main()

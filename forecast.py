"""Forecast PM2.5 for the next 12 hours and recommend the cleanest practice window.

Key idea: not every station can be trusted. Stations whose last reading is older than
MAX_AGE_H hours are marked "stale" and ignored, and the recommendation says how far away
the nearest *reliable* station is. A naive app would just use the closest station,
even one that stopped reporting years ago.

Usage:  python forecast.py                       (central Delhi)
        python forecast.py --lat 28.55 --lon 77.19 --window 2
Needs:  OPENAQ_API_KEY environment variable, and model/ from train_model.py
Writes: data/forecast.json
"""
import argparse
import json
import math
import os
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import xgboost as xgb

from train_model import HORIZONS, station_frames

BASE = "https://api.openaq.org/v3"
MAX_AGE_H = 3.0          # a station older than this is "stale" and ignored
LOOKBACK_H = 48          # hours of history needed for the 24h features
CENTER = (28.6139, 77.2090)
RADIUS_M = 25000
HORIZON_HOURS = 12

# CPCB PM2.5 categories (ug/m3). Official bands are defined for 24h averages,
# so applying them to hourly values is an approximation. Say so in the writeup.
BANDS = [(30, "Good"), (60, "Satisfactory"), (90, "Moderate"),
         (120, "Poor"), (250, "Very poor"), (math.inf, "Severe")]


def category(pm):
    return next(name for limit, name in BANDS if pm <= limit)


def api_get(path, params=None):
    headers = {"X-API-Key": os.environ["OPENAQ_API_KEY"]}
    for attempt in range(5):
        r = requests.get(f"{BASE}{path}", headers=headers, params=params, timeout=30)
        if r.status_code == 429:
            time.sleep(10 * (attempt + 1))
            continue
        r.raise_for_status()
        time.sleep(1.1)
        return r.json()
    raise RuntimeError("rate limited too many times")


def fetch_locations():
    """Every station near Delhi that measures PM2.5, with how old its last reading is."""
    res = api_get("/locations", {"coordinates": f"{CENTER[0]},{CENTER[1]}",
                                 "radius": RADIUS_M, "parameters_id": 2, "limit": 1000})["results"]
    now = datetime.now(timezone.utc)
    rows = []
    for loc in res:
        sensor_id = None
        for s in loc.get("sensors", []):
            if (s.get("parameter") or {}).get("name") == "pm25":
                sensor_id = s["id"]
        last = (loc.get("datetimeLast") or {}).get("utc")
        age = None
        if last:
            age = (now - datetime.fromisoformat(last.replace("Z", "+00:00"))).total_seconds() / 3600
        c = loc.get("coordinates") or {}
        rows.append({"location_id": loc["id"], "name": loc["name"],
                     "lat": c.get("latitude"), "lon": c.get("longitude"),
                     "sensor_id": sensor_id, "last_utc": last, "age_hours": age})
    df = pd.DataFrame(rows)
    return df.dropna(subset=["lat", "lon"]).reset_index(drop=True)


def fetch_recent(stations):
    """Last ~48 hours of hourly PM2.5 for the given stations."""
    now = datetime.now(timezone.utc)
    start = (now - timedelta(hours=LOOKBACK_H)).strftime("%Y-%m-%dT%H:%M:%SZ")
    end = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    series = {}
    for st in stations.itertuples():
        try:
            res = api_get(f"/sensors/{int(st.sensor_id)}/hours",
                          {"datetime_from": start, "datetime_to": end, "limit": 100})["results"]
        except Exception as e:
            print("  failed:", st.name, e)
            continue
        pts = {}
        for m in res:
            ts = ((m.get("period") or {}).get("datetimeFrom") or {}).get("utc")
            v = m.get("value")
            if ts and v is not None and 0 <= v <= 1500:
                pts[pd.Timestamp(ts).floor("h")] = v
        if pts:
            series[st.location_id] = pd.Series(pts)
    return pd.DataFrame(series)


def make_wide(raw):
    end = pd.Timestamp.now(tz="UTC").floor("h")
    idx = pd.date_range(end - pd.Timedelta(hours=LOOKBACK_H), end, freq="h")
    wide = raw.reindex(idx)
    wide = wide.interpolate(limit=3, limit_area="inside").ffill(limit=int(MAX_AGE_H))
    return wide


def forecast_stations(wide, locs, model, features, metrics):
    st = locs.set_index("location_id")[["lat", "lon"]]
    st = st.fillna(st.mean())
    mae_h = np.array([metrics[str(h)]["mae_model"] for h in HORIZONS])
    hours = np.arange(1, HORIZON_HOURS + 1)
    t_now = wide.index[-1]

    base_rows = []
    for f in station_frames(wide, st):
        last = f.iloc[-1]
        if pd.isna(last["pm"]) or pd.isna(last["lag24"]) or pd.isna(last["roll24"]):
            continue                      # not enough recent history for this station
        base_rows.append(last)

    out = {}
    if not base_rows:
        return out, t_now
    X = []
    for row in base_rows:
        for h in HORIZONS:
            r = row.copy()
            r["horizon"] = h
            X.append(r)
    X = pd.DataFrame(X)
    X["pred"] = np.expm1(model.predict(X[features]))
    for sid, g in X.groupby("station"):
        g = g.sort_values("horizon")
        pm = np.interp(hours, g["horizon"], g["pred"])
        err = np.interp(hours, HORIZONS, mae_h)
        out[sid] = {"now": float(g["pm"].iloc[0]),
                    "pm25": [float(v) for v in pm],
                    "err": [float(v) for v in err]}
    return out, t_now


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2 +
         math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 6371 * 2 * math.asin(math.sqrt(a))


def best_window(pm25, window):
    means = [np.mean(pm25[i:i + window]) for i in range(len(pm25) - window + 1)]
    i = int(np.argmin(means))
    return i, float(means[i])


def recommend(lat, lon, stations, window=2, k=3, max_km=15):
    """stations: list of dicts with name, lat, lon, age_hours, status, forecast (or None)."""
    for s in stations:
        s["km"] = haversine_km(lat, lon, s["lat"], s["lon"])
    nearest_any = min(stations, key=lambda s: s["km"])
    usable = sorted([s for s in stations if s["status"] != "stale" and s["forecast"]],
                    key=lambda s: s["km"])
    usable = [s for s in usable if s["km"] <= max_km][:k]
    if not usable:
        return {"ok": False, "reason": f"No reliable station within {max_km} km."}

    w = np.array([1 / max(s["km"], 0.5) for s in usable])
    w = w / w.sum()
    pm = sum(wi * np.array(s["forecast"]["pm25"]) for wi, s in zip(w, usable))
    err = sum(wi * np.array(s["forecast"]["err"]) for wi, s in zip(w, usable))
    i, avg = best_window(pm, window)

    d = usable[0]["km"]
    confidence = "high" if d < 3 else "medium" if d < 7 else "low"
    skipped = None
    if nearest_any["status"] == "stale":
        age = nearest_any["age_hours"]
        skipped = (f"Closest station {nearest_any['name']} ({nearest_any['km']:.1f} km) was ignored: "
                   f"last reading {age / 24:.0f} days ago" if age and age > 48 else
                   f"Closest station {nearest_any['name']} ({nearest_any['km']:.1f} km) was ignored: "
                   f"last reading {age:.0f} h ago")
    return {"ok": True, "start_hour": i + 1, "window_hours": window,
            "avg_pm25": round(avg, 0), "category": category(avg),
            "typical_error": round(float(np.mean(err[i:i + window])), 0),
            "now_estimate": round(float(sum(wi * s["forecast"]["pm25"][0]
                                            for wi, s in zip(w, usable))), 0),
            "confidence": confidence,
            "based_on": [{"name": s["name"], "km": round(s["km"], 1),
                          "age_hours": round(s["age_hours"], 1)} for s in usable],
            "skipped_note": skipped,
            "curve": [round(float(v), 0) for v in pm]}


def run(lat, lon, window):
    model = xgb.XGBRegressor()
    model.load_model("model/pm25_xgb.json")
    features = json.load(open("model/features.json"))
    metrics = json.load(open("model/metrics.json"))

    print("Fetching stations...")
    locs = fetch_locations()
    has_sensor = locs.sensor_id.notna() & locs.age_hours.notna()
    locs = locs[has_sensor].reset_index(drop=True)
    candidates = locs[locs.age_hours <= MAX_AGE_H]
    print(f"{len(locs)} stations, {len(candidates)} reported in the last {MAX_AGE_H:.0f} hours")

    print(f"Fetching recent readings for {len(candidates)} stations (about a minute)...")
    raw = fetch_recent(candidates)
    wide = make_wide(raw)
    fc, t_now = forecast_stations(wide, locs, model, features, metrics)

    stations = []
    for r in locs.itertuples():
        age = float(r.age_hours)
        status = "stale" if age > MAX_AGE_H else ("fresh" if age <= 1.5 else "delayed")
        stations.append({"id": int(r.location_id), "name": r.name, "lat": float(r.lat),
                         "lon": float(r.lon), "age_hours": age, "status": status,
                         "forecast": fc.get(r.location_id)})

    rec = recommend(lat, lon, stations, window)
    local_now = t_now.tz_convert("Asia/Kolkata")
    print(f"\nForecast made at {local_now:%d %b %H:%M} IST for ({lat}, {lon})")
    if not rec["ok"]:
        print(rec["reason"])
    else:
        start = local_now + pd.Timedelta(hours=rec["start_hour"])
        end = start + pd.Timedelta(hours=rec["window_hours"])
        print(f"Best {rec['window_hours']}-hour window: {start:%a %H:%M} to {end:%H:%M} IST")
        print(f"  expected PM2.5 {rec['avg_pm25']:.0f} ug/m3 (+/- {rec['typical_error']:.0f}), "
              f"{rec['category']}; right now about {rec['now_estimate']:.0f}")
        print(f"  confidence: {rec['confidence']}")
        for b in rec["based_on"]:
            print(f"  based on {b['name']} ({b['km']} km, reported {b['age_hours']} h ago)")
        if rec["skipped_note"]:
            print("  " + rec["skipped_note"])
        print("  next 12h:", rec["curve"])

    os.makedirs("data", exist_ok=True)
    with open("data/forecast.json", "w") as fh:
        json.dump({"generated_at": local_now.isoformat(), "horizon_mae": metrics,
                   "recommendation": rec, "stations": stations}, fh, indent=1)
    print("\nSaved data/forecast.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", type=float, default=CENTER[0])
    ap.add_argument("--lon", type=float, default=CENTER[1])
    ap.add_argument("--window", type=int, default=2)
    a = ap.parse_args()
    run(a.lat, a.lon, a.window)

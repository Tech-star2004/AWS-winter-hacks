import os, time, json
from datetime import datetime, timedelta, timezone
import requests
import pandas as pd

KEY = os.environ["OPENAQ_API_KEY"]
BASE = "https://api.openaq.org/v3"
HEADERS = {"X-API-Key": KEY}
os.makedirs("data", exist_ok=True)


def get(path, params=None):
    for attempt in range(5):
        r = requests.get(f"{BASE}{path}", headers=HEADERS, params=params, timeout=30)
        if r.status_code == 429:  # rate limited: wait and retry
            time.sleep(10 * (attempt + 1))
            continue
        r.raise_for_status()
        time.sleep(1.1)
        return r.json()
    raise RuntimeError("rate limited too many times")


now = datetime.now(timezone.utc)

# 1. Every station near Delhi that measures PM2.5, with how stale it is
locs = get("/locations", {"coordinates": "28.6139,77.2090", "radius": 25000,
                          "parameters_id": 2, "limit": 1000})["results"]
rows = []
for loc in locs:
    last = (loc.get("datetimeLast") or {}).get("utc")
    sensor_id = None
    for s in loc.get("sensors", []):
        if (s.get("parameter") or {}).get("name") == "pm25":
            sensor_id = s["id"]
    age_h = None
    if last:
        last_dt = datetime.fromisoformat(last.replace("Z", "+00:00"))
        age_h = (now - last_dt).total_seconds() / 3600
    c = loc.get("coordinates") or {}
    rows.append({"location_id": loc["id"], "name": loc["name"],
                 "lat": c.get("latitude"), "lon": c.get("longitude"),
                 "sensor_id": sensor_id, "last_utc": last, "age_hours": age_h})

stations = pd.DataFrame(rows)
stations.to_csv("data/stations.csv", index=False)
fresh = stations[(stations.age_hours < 6) & stations.sensor_id.notna()]
print(f"{len(stations)} stations found, {len(fresh)} reported in the last 6 hours")

# 2. Hourly PM2.5 for the last 30 days from up to 25 fresh stations
start = (now - timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
end = now.strftime("%Y-%m-%dT%H:%M:%SZ")
out = []
for st in fresh.head(25).itertuples():
    try:
        res = get(f"/sensors/{int(st.sensor_id)}/hours",
                  {"datetime_from": start, "datetime_to": end, "limit": 1000})["results"]
    except Exception as e:
        print("failed:", st.name, e)
        continue
    if res and not out:
        print("sample record:", json.dumps(res[0])[:400])
    for m in res:
        ts = ((m.get("period") or {}).get("datetimeFrom") or {}).get("utc")
        out.append({"location_id": st.location_id, "name": st.name,
                    "time": ts, "pm25": m.get("value")})
    print(st.name, len(res), "rows")

df = pd.DataFrame(out)
df.to_csv("data/pm25_hourly.csv", index=False)
print("saved", len(df), "rows from", df.location_id.nunique(), "stations")
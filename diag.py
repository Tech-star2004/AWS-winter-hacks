"""Check how fresh OpenAQ's hourly data is compared with its raw measurements."""
from datetime import datetime, timedelta, timezone

import forecast

locs = forecast.fetch_locations()
locs = locs[locs.sensor_id.notna() & (locs.age_hours <= 3)].head(4)
now = datetime.now(timezone.utc)
print("now (UTC):", now.strftime("%Y-%m-%d %H:%M"))
start = (now - timedelta(hours=48)).strftime("%Y-%m-%dT%H:%M:%SZ")
end = now.strftime("%Y-%m-%dT%H:%M:%SZ")

for r in locs.itertuples():
    print(f"\n{r.name} | station says last reading {r.age_hours:.1f} h ago")
    for ep in ("hours", "measurements"):
        try:
            res = forecast.api_get(f"/sensors/{int(r.sensor_id)}/{ep}",
                                   {"datetime_from": start, "datetime_to": end,
                                    "limit": 1000})["results"]
            ts = []
            for m in res:
                t = ((m.get("period") or {}).get("datetimeFrom") or {}).get("utc")
                t = t or (m.get("datetime") or {}).get("utc")
                if t:
                    ts.append(t)
            ts.sort()
            print(f"   /{ep}: {len(ts)} rows, newest starts at {ts[-1] if ts else None}")
        except Exception as e:
            print(f"   /{ep}: error {e}")

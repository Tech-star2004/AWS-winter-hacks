import json, math
d = json.load(open("data/forecast.json"))["stations"]

def km(a, b):
    p1, p2 = math.radians(a["lat"]), math.radians(b["lat"])
    x = math.sin((p2-p1)/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(math.radians(b["lon"]-a["lon"])/2)**2
    return 6371 * 2 * math.asin(math.sqrt(x))

live = [s for s in d if s["status"] != "stale" and s["forecast"]]
dead = [s for s in d if s["age_hours"] > 48]
rows = []
for s in dead:
    n = min(live, key=lambda l: km(s, l))
    rows.append((km(s, n), s, n))
for dist, s, n in sorted(rows, key=lambda r: -r[0])[:12]:
    print(f'{s["name"][:42]:42} {s["lat"]:.4f} {s["lon"]:.4f}  nearest live: {n["name"][:28]} {dist:.1f} km')
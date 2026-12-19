import json
d = json.load(open("data/forecast.json"))
stale = [s for s in d["stations"] if s["status"] == "stale"]
print(len(stale), "stale stations")
for s in sorted(stale, key=lambda s: s["age_hours"]):
    print(f'{s["name"][:45]:45} {s["lat"]:.4f} {s["lon"]:.4f}  last reading {s["age_hours"]/24:.0f} days ago')
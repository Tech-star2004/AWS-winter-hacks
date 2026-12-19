import os, requests

KEY = os.environ["OPENAQ_API_KEY"]
r = requests.get(
    "https://api.openaq.org/v3/locations",
    headers={"X-API-Key": KEY},
    params={"coordinates": "28.6139,77.2090", "radius": 25000,
            "parameters_id": 2, "limit": 100},
    timeout=30,
)
print(r.status_code)
for loc in r.json().get("results", []):
    print(loc["id"], loc["name"], loc.get("datetimeLast"))
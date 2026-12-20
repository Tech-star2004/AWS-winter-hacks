"""Clear Air Window: one Lambda behind a Function URL.

GET /                  -> the web page
GET /api/recommend     -> JSON: best practice window for a point in Delhi-NCR

Reads forecast.json (made by forecast.py) from S3. Standard library + boto3 only.
Environment variables: BUCKET (required), KEY (default forecast.json)
"""
import json
import math
import os
import time
from datetime import datetime, timedelta, timezone

BUCKET = os.environ.get("BUCKET", "")
KEY = os.environ.get("KEY", "forecast.json")
LOCAL_FILE = os.environ.get("LOCAL_FORECAST")      # for testing on a laptop
_cache = {"t": 0, "data": None}

BANDS = [(30, "Good"), (60, "Satisfactory"), (90, "Moderate"),
         (120, "Poor"), (250, "Very poor"), (math.inf, "Severe")]


def category(pm):
    return next(name for limit, name in BANDS if pm <= limit)


def load_forecast():
    if _cache["data"] and time.time() - _cache["t"] < 60:
        return _cache["data"]
    if LOCAL_FILE:
        data = json.load(open(LOCAL_FILE))
    else:
        import boto3
        obj = boto3.client("s3").get_object(Bucket=BUCKET, Key=KEY)
        data = json.loads(obj["Body"].read())
    _cache.update(t=time.time(), data=data)
    return data


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2 +
         math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 6371 * 2 * math.asin(math.sqrt(a))


def age_text(hours):
    if hours is None:
        return "unknown"
    if hours > 48:
        return f"{hours / 24:.0f} days ago"
    return f"{hours:.0f} h ago" if hours >= 1.5 else "under 2 h ago"


def recommend(fc, lat, lon, window, first, last, k=3, max_km=15):
    gen = datetime.fromisoformat(fc["generated_at"])           # local time, hour-aligned
    stations = [(haversine_km(lat, lon, s["lat"], s["lon"]), s) for s in fc["stations"]]
    if not stations:
        return {"ok": False, "reason": "No stations in the forecast file."}
    nearest_km, nearest = min(stations, key=lambda x: x[0])
    usable = sorted([(d, s) for d, s in stations
                     if s["status"] not in ("stale", "no_data") and s.get("forecast")
                     and d <= max_km], key=lambda x: x[0])[:k]

    naive = {"name": nearest["name"], "km": round(nearest_km, 1), "status": nearest["status"],
             "last_reading": age_text(nearest["age_hours"])}
    if not usable:
        return {"ok": False, "reason": f"No reliable station within {max_km} km of this point.",
                "naive": naive}

    w = [1 / max(d, 0.5) for d, _ in usable]
    tot = sum(w)
    w = [x / tot for x in w]
    n = len(usable[0][1]["forecast"]["pm25"])
    pm = [sum(wi * s["forecast"]["pm25"][i] for wi, (_, s) in zip(w, usable)) for i in range(n)]
    err = [sum(wi * s["forecast"]["err"][i] for wi, (_, s) in zip(w, usable)) for i in range(n)]

    now_local = datetime.now(gen.tzinfo)
    k0 = 0                                   # skip hours that have already started
    while k0 < n and gen + timedelta(hours=k0 + 1) < now_local - timedelta(minutes=30):
        k0 += 1
    if k0 > n - window:
        return {"ok": False, "reason": "This forecast is out of date. Please refresh it and try again.",
                "naive": naive}

    best = None
    for i in range(k0, n - window + 1):
        start = gen + timedelta(hours=i + 1)
        end = start + timedelta(hours=window)
        if start.hour < first or (end - timedelta(minutes=1)).hour >= last \
                or end.date() != start.date():
            continue
        avg = sum(pm[i:i + window]) / window
        if best is None or avg < best[1]:
            best = (i, avg)
    if best is None:
        return {"ok": False, "reason": "No window inside your practice hours in the next 12 hours.",
                "naive": naive}
    i, avg = best

    d0 = usable[0][0]
    conf = "high" if d0 < 3 else "medium" if d0 < 7 else "low"
    skipped = None
    if nearest["status"] in ("stale", "no_data"):
        why = ("it has no recent hourly readings" if nearest["status"] == "no_data"
               else f"its last reading was {age_text(nearest['age_hours'])}")
        skipped = (f"The closest station, {nearest['name']} ({nearest_km:.1f} km away), "
                   f"was ignored because {why}.")
    start = gen + timedelta(hours=i + 1)
    age_now = (datetime.now(timezone.utc) - gen).total_seconds() / 3600
    return {
        "ok": True,
        "forecast_made": gen.strftime("%a %H:%M"),
        "forecast_age_hours": round(age_now, 1),
        "window": {"day": start.strftime("%a"), "start": start.strftime("%H:%M"),
                   "end": (start + timedelta(hours=window)).strftime("%H:%M"), "hours": window},
        "avg_pm25": round(avg), "category": category(avg),
        "typical_error": round(sum(err[i:i + window]) / window),
        "now_estimate": round(pm[k0]), "now_category": category(pm[k0]),
        "confidence": conf,
        "based_on": [{"name": s["name"], "km": round(d, 1),
                      "reported": age_text(s["age_hours"])} for d, s in usable],
        "skipped": skipped, "naive": naive,
        "best_index": i - k0,
        "curve": [{"label": (gen + timedelta(hours=j + 1)).strftime("%H:%M"),
                   "pm": round(v), "category": category(v)} for j, v in enumerate(pm) if j >= k0],
    }


def respond(code, body, ctype="application/json"):
    return {"statusCode": code,
            "headers": {"Content-Type": ctype + "; charset=utf-8", "Cache-Control": "no-store"},
            "body": body if isinstance(body, str) else json.dumps(body)}


def lambda_handler(event, context):
    path = event.get("rawPath", "/")
    if path in ("/", "/index.html"):
        return respond(200, PAGE, "text/html")
    if path == "/api/recommend":
        q = event.get("queryStringParameters") or {}
        try:
            lat, lon = float(q["lat"]), float(q["lon"])
            window = int(q.get("window", 2))
            first, last = int(q.get("from", 6)), int(q.get("to", 20))
            assert 28.0 <= lat <= 29.2 and 76.6 <= lon <= 78.0      # Delhi-NCR box
            assert 1 <= window <= 4 and 0 <= first < last <= 24
        except Exception:
            return respond(400, {"ok": False, "reason": "Please pick a location inside Delhi-NCR."})
        try:
            return respond(200, recommend(load_forecast(), lat, lon, window, first, last))
        except Exception as e:
            print("error:", repr(e))
            return respond(500, {"ok": False, "reason": "Forecast data is not available right now."})
    return respond(404, {"ok": False, "reason": "Not found"})


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Clear Air Window</title>
<style>
:root{--bg:#f6f8fb;--card:#fff;--ink:#16202c;--mute:#5d6b7a;--line:#e1e7ee;--accent:#1565c0;--btn:#1565c0}
@media (prefers-color-scheme:dark){:root{--bg:#10151b;--card:#18202a;--ink:#e8eef5;--mute:#9aa8b8;--line:#2a3542;--accent:#64b5f6;--btn:#1e66b8}}
*{box-sizing:border-box}body{margin:0;font:16px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--ink)}
main{max-width:720px;margin:0 auto;padding:16px}
h1{font-size:1.5rem;margin:8px 0 2px}.sub{color:var(--mute);margin:0 0 16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px;margin-bottom:14px}
label{display:block;font-size:.85rem;color:var(--mute);margin:10px 0 4px}
select,input,button{font:inherit;padding:10px;border-radius:10px;border:1px solid var(--line);background:var(--card);color:var(--ink);width:100%}
.row{display:grid;grid-template-columns:1fr 1fr;gap:10px}
button{background:var(--btn);color:#fff;border:0;font-weight:600;margin-top:14px;cursor:pointer}
button.alt{background:transparent;color:var(--accent);border:1px solid var(--accent);margin-top:8px}
.big{font-size:2rem;font-weight:700;margin:4px 0}.pill{display:inline-block;padding:2px 10px;border-radius:99px;color:#fff;font-weight:600;font-size:.9rem}
.mute{color:var(--mute);font-size:.9rem}.warn{border-left:4px solid #fb8c00;padding:8px 12px;background:rgba(251,140,0,.1);border-radius:8px;margin:10px 0}
.good{border-left:4px solid #2e9e5b;padding:8px 12px;background:rgba(46,158,91,.1);border-radius:8px;margin:10px 0}
ul{padding-left:18px;margin:6px 0}svg{width:100%;height:auto;display:block}
.cmp{display:grid;grid-template-columns:1fr 1fr;gap:10px}.cmp>div{padding:10px;border:1px solid var(--line);border-radius:10px}
</style></head><body><main>
<h1>Clear Air Window</h1>
<p class="sub">When should your team practice today? A winter-smog forecast for Delhi-NCR that ignores broken air-quality stations.</p>
<div class="card">
<label for="place">Ground</label>
<select id="place"></select>
<div class="row">
<div><label for="win">Session length</label><select id="win"><option value="1">1 hour</option><option value="2" selected>2 hours</option><option value="3">3 hours</option></select></div>
<div><label for="hrs">Practice hours</label><select id="hrs"><option value="6-20" selected>6 AM to 8 PM</option><option value="6-10">Morning, 6 to 10</option><option value="15-20">Evening, 3 to 8 PM</option><option value="0-24">Any time, next 12 hours</option></select></div>
</div>
<button id="go">Find the best window</button>
<button id="geo" class="alt">Use my location</button>
</div>
<div id="out"></div>
<p class="mute">Forecast: XGBoost model trained on one month of OpenAQ data, refreshed on demand. Categories use CPCB PM2.5 bands (defined for 24-hour averages, so treat hourly values as approximate). Not medical advice.</p>
</main>
<script>
const PLACES=[
 ["Near New Moti Bagh (nearest station silent 6 months)",28.5783,77.1840],
 ["Near Dr. Karni Singh Shooting Range",28.4997,77.2649],
 ["Near Jawaharlal Nehru Stadium",28.5829,77.2322],
 ["Near Major Dhyan Chand National Stadium",28.6125,77.2352],
 ["Near Rohini",28.7407,77.0577],
 ["Central Delhi (Connaught Place)",28.6315,77.2167]];
const COL={"Good":"#2e9e5b","Satisfactory":"#7cb342","Moderate":"#f9a825","Poor":"#fb8c00","Very poor":"#e53935","Severe":"#8e24aa"};
const $=id=>document.getElementById(id);
PLACES.forEach((p,i)=>{const o=document.createElement("option");o.value=i;o.textContent=p[0];$("place").appendChild(o)});
function esc(s){const d=document.createElement("div");d.textContent=String(s);return d.innerHTML}
function pill(c){return '<span class="pill" style="background:'+COL[c]+'">'+esc(c)+'</span>'}
async function run(lat,lon){
  $("out").innerHTML='<div class="card mute">Checking live stations...</div>';
  const [f,t]=$("hrs").value.split("-");
  const q=new URLSearchParams({lat,lon,window:$("win").value,from:f,to:t});
  let r;try{r=await (await fetch("/api/recommend?"+q)).json()}catch(e){r={ok:false,reason:"Could not reach the server."}}
  if(!r.ok){let h='<div class="card"><b>'+esc(r.reason)+'</b></div>';$("out").innerHTML=h;return}
  const w=r.window;let h='<div class="card"><div class="mute">Best '+w.hours+'-hour window</div>'
   +'<div class="big">'+esc(w.day)+' '+esc(w.start)+' to '+esc(w.end)+'</div>'
   +'<div>Expected PM2.5 about <b>'+r.avg_pm25+'</b> &micro;g/m&sup3; (typical error &plusmn;'+r.typical_error+') '+pill(r.category)+'</div>'
   +'<div class="mute">Right now about '+r.now_estimate+' ('+esc(r.now_category)+'). Confidence: <b>'+esc(r.confidence)+'</b>.</div>';
  if(['Poor','Very poor','Severe'].includes(r.category))h+='<div class="warn"><b>Even the best window is '+esc(r.category)+'.</b> Consider a shorter or lighter session, or moving indoors.</div>';
  if(r.skipped)h+='<div class="warn"><b>Broken station skipped.</b> '+esc(r.skipped)+' A basic app would have used it.</div>';
  h+='<div class="mute">Based on:</div><ul>'+r.based_on.map(b=>'<li>'+esc(b.name)+', '+b.km+' km away, reported '+esc(b.reported)+'</li>').join("")+'</ul>';
  if(r.forecast_age_hours>4)h+='<div class="warn">This forecast is '+r.forecast_age_hours+' hours old and should be refreshed.</div>';
  h+='<div class="mute">Forecast made '+esc(r.forecast_made)+' IST</div></div>';
  // chart
  const c=r.curve,W=640,H=190,bw=W/c.length,mx=Math.max(...c.map(x=>x.pm),50);
  let s='<svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="Forecast PM2.5 for the next 12 hours">';
  c.forEach((x,i)=>{const bh=(x.pm/mx)*(H-50),y=H-30-bh,inW=i>=r.best_index&&i<r.best_index+w.hours;
    s+='<rect x="'+(i*bw+4)+'" y="'+y+'" width="'+(bw-8)+'" height="'+bh+'" rx="4" fill="'+COL[x.category]+'" opacity="'+(inW?1:.55)+'"'+(inW?' stroke="currentColor" stroke-width="2"':'')+'/>'
     +'<text x="'+(i*bw+bw/2)+'" y="'+(y-4)+'" font-size="12" text-anchor="middle" fill="currentColor">'+x.pm+'</text>'
     +'<text x="'+(i*bw+bw/2)+'" y="'+(H-12)+'" font-size="11" text-anchor="middle" fill="currentColor" opacity=".7">'+esc(x.label)+'</text>'});
  h+='<div class="card"><b>Next 12 hours</b> <span class="mute">(outlined bars = your best window)</span>'+s+'</svg></div>';
  const n=r.naive;
  h+='<div class="card"><b>Why it matters</b><div class="cmp" style="margin-top:8px"><div><div class="mute">A basic app uses the closest station</div><b>'+esc(n.name)+'</b><div class="mute">'+n.km+' km away, status: '+esc(n.status)+', last reading '+esc(n.last_reading)+'</div></div>'
   +'<div><div class="mute">Clear Air Window uses live stations</div><b>'+r.based_on.length+' stations</b><div class="mute">nearest reliable one is '+r.based_on[0].km+' km away</div></div></div></div>';
  $("out").innerHTML=h;
}
$("go").onclick=()=>{const p=PLACES[$("place").value];run(p[1],p[2])};
$("geo").onclick=()=>{navigator.geolocation?navigator.geolocation.getCurrentPosition(p=>run(p.coords.latitude,p.coords.longitude),()=>{$("out").innerHTML='<div class="card">Location is blocked. Pick a ground from the list instead.</div>'}):0};
</script></body></html>"""

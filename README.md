# Clear Air Window

**When should your team practice today?** A winter-smog forecast for Delhi-NCR that finds the cleanest practice window for a sports ground, and refuses to trust air-quality stations that have stopped reporting.

Built for **Winter Hacks** (WeMakeDevs x AWS Builder Center, Bharat Builds Tour), 17-20 December 2026.

**Live demo:** `https://afzlgh3jjjof7v4cw63irhtzca0nafpz.lambda-url.ap-south-1.on.aws/`
**Demo video:** `<paste your YouTube link here>`

---

## The problem

In winter, a cricket captain, a coach or a morning runner in Delhi-NCR wants one answer: *what is the cleanest time to be outside today?* Air-quality apps show a number from the nearest station. But that station may not be telling the truth.

When we pulled every PM2.5 station within 25 km of central Delhi from OpenAQ, we found **94 stations, of which 32 were stale. 30 of those had not reported in over six months** (some in more than eight years). Several sports venues in the data, such as Jawaharlal Nehru Stadium and the Dr. Karni Singh Shooting Range, only have dead records under that name, and the same physical station often appears under several IDs with only one still live. An app that simply picks the closest station can end up reading a station that went silent half a year ago.

## What it does

1. Pulls live PM2.5 readings for every station near Delhi.
2. **Ignores stations that have gone silent** and tells the user which one it skipped and why.
3. Forecasts PM2.5 for the next 12 hours at each live station with an XGBoost model.
4. For the user's chosen ground, blends the three nearest *reliable* stations (weighted by distance) and picks the best practice window inside the user's practice hours (for example 6 AM to 8 PM).
5. Shows the window, the expected PM2.5 and its air-quality category, a typical-error range, a confidence level based on how far the nearest reliable station is, and a side-by-side comparison with what a basic "nearest station" app would have used.

## Architecture

```mermaid
flowchart LR
    A["OpenAQ API<br/>live PM2.5 measurements"] --> B["forecast.py<br/>features + XGBoost<br/>+ stale-station filter"]
    M["Trained XGBoost model<br/>(model/)"] --> B
    B -->|"forecast.json"| S[("Amazon S3")]
    S --> L["AWS Lambda<br/>+ Function URL"]
    U["Browser<br/>web page"] -->|"GET /api/recommend"| L
    L -->|"best window, confidence,<br/>skipped stations"| U
```

**AWS services used**

- **AWS Lambda** with a **Function URL**: one function serves both the web page and the recommendation API. It uses only the Python standard library and boto3.
- **Amazon S3**: stores the latest forecast file that the Lambda reads.
- **IAM**: a scoped read-only policy that lets the function read one file.

## The model

- **Data:** 30 days of hourly PM2.5 from 25 live stations (15,659 readings, 19 Nov to 19 Dec 2026), from OpenAQ.
- **Features:** recent readings and lags (1 to 24 h), rolling mean and spread, hour of day, day of week, the Delhi-wide level at that hour, how far the station is above or below the city, and station location.
- **Targets:** PM2.5 at 1, 3, 6, 9 and 12 hours ahead (log-transformed), one model for all horizons.
- **Evaluation:** time-based hold-out, the last 5 days, never seen in training, compared with a "same as now" baseline.

| Hours ahead | Model MAE (ug/m3) | Baseline MAE | Improvement |
|---|---|---|---|
| 1 | 16.9 | 18.3 | 7.9% |
| 3 | 29.4 | 41.8 | 29.7% |
| 6 | 37.3 | 58.4 | 36.2% |
| 9 | 42.4 | 61.7 | 31.3% |
| 12 | 43.1 | 62.4 | 30.9% |

## Findings along the way

- OpenAQ's **hourly roll-up endpoint trailed the real data by about 11 to 13 hours** when we tested it, while the raw measurements were about an hour old. The training data uses the hourly endpoint (history is complete), but the live forecast uses raw measurements averaged into hours, aligned the same way.
- Because data still arrives a couple of hours late, each station is forecast from its own latest reading, and hour *k* from now uses the model's (*k* + lag)-hour-ahead prediction.

## Limitations (honest ones)

- One month of data and a 5-day test set. The test stations were also in the training set, so we have not shown the model works on stations it has never seen.
- Forecasts look at most 12 hours ahead. Because live data trails the clock, the last few hours of the chart hold flat at the 12-hour value.
- The forecast file is refreshed when `forecast.py` is run and uploaded to S3. It is **not yet scheduled** (see next steps). The page warns if the forecast is more than 4 hours old and refuses to show windows that have passed.
- Air-quality categories follow the CPCB PM2.5 bands, which are defined for 24-hour averages. Applying them to hourly values is approximate.
- Confidence is based on distance to the nearest reliable station, not a statistical interval. The "typical error" is the model's average hold-out error for that horizon.
- Not medical advice.

## Next steps

- Run `forecast.py` on a schedule with Amazon EventBridge, as a Lambda container image, and store history in DynamoDB.
- Validate on stations the model has never seen, and train on a full winter season.
- Add forecasts beyond 12 hours and SMS or WhatsApp alerts for a team's practice slot.

## Run it yourself

```bash
pip install pandas requests xgboost scikit-learn boto3
export OPENAQ_API_KEY=...           # free key from OpenAQ
python fetch_data.py                # 30 days of hourly history -> data/
python train_model.py               # trains and evaluates -> model/
python forecast.py --lat 28.5783 --lon 77.1840
aws s3 cp data/forecast.json s3://<your-bucket>/forecast.json
```

Then deploy `lambda/lambda_function.py` as a Python 3.12 Lambda with a Function URL, the environment variable `BUCKET`, and read access to the bucket.

## Repository layout

| Path | What it is |
|---|---|
| `fetch_data.py` | Finds stations and downloads 30 days of hourly PM2.5 |
| `train_model.py` | Feature building, XGBoost training, hold-out evaluation |
| `forecast.py` | Live forecast, stale-station filter and recommendation logic |
| `lambda/lambda_function.py` | The AWS Lambda: web page and API |
| `model/` | Trained model, feature list and metrics |
| `data/` | Station list, history and the latest forecast |
| `test_openaq.py`, `stale_demo.py`, `demo_points.py` | Exploration scripts used to examine the data |

## How this was built, and AI tools used

This project was built with the help of **Claude (Anthropic's AI assistant)**, which helped plan the approach and write the code and this document. I chose the idea and scope, set up the AWS account and services, ran every script against live data, tested the deployed app, and made the decisions along the way. Data is from [OpenAQ](https://openaq.org), used under its terms.

*Author: Lakshmi Narasimha Reddy Nandipati (VIT-AP University)*

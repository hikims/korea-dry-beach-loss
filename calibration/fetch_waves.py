"""Hourly ERA5 ocean-wave reanalysis (Open-Meteo marine API, no key) at the grid point nearest the site, 1984-2025.
Writes data/waves_era5.csv: time (UTC), wave_height (m), wave_direction (deg, coming from), wave_period (s),
wave_peak_period (s)."""
import time, json
import requests
import pandas as pd
import sitecfg as st

VARS = "wave_height,wave_direction,wave_period,wave_peak_period"
frames = []
for y0 in range(1984, 2026, 3):
    y1 = min(y0 + 2, 2025)
    for attempt in range(4):
        r = requests.get("https://marine-api.open-meteo.com/v1/marine", timeout=120, params=dict(
            latitude=st.WAVE_POINT[0], longitude=st.WAVE_POINT[1], hourly=VARS, models="era5_ocean",
            start_date=f"{y0}-01-01", end_date=f"{y1}-12-31", timezone="GMT"))
        if r.status_code == 200:
            break
        print("retry", y0, r.status_code, r.text[:120]); time.sleep(20)
    j = r.json()
    df = pd.DataFrame(j["hourly"])
    frames.append(df)
    print(y0, y1, len(df), j["latitude"], j["longitude"], df["wave_height"].isna().mean().round(3), flush=True)
    time.sleep(2)
df = pd.concat(frames, ignore_index=True)
df.to_csv("data/waves_era5.csv", index=False)
print(df.describe().round(2))

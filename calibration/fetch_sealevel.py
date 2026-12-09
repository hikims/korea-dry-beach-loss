"""Hourly sea level (tide and surge of a global ocean model, Open-Meteo marine API, no key) near the active site.
Writes data/sealevel_<site>.csv: time (UTC), sea_level_height_msl (m). Used only as an optional term of the
observation operator; values before the start of the model archive are missing."""
import time
import requests
import pandas as pd
import sitecfg as st

frames = []
for y in range(2017, 2026):
    for attempt in range(4):
        r = requests.get("https://marine-api.open-meteo.com/v1/marine", timeout=120, params=dict(
            latitude=st.C["lat"], longitude=st.C["lon"] + 0.07, hourly="sea_level_height_msl",
            start_date=f"{y}-01-01", end_date=f"{y}-12-31", timezone="GMT"))
        if r.status_code == 200:
            break
        print("retry", y, r.status_code, r.text[:120]); time.sleep(15)
    j = r.json()
    df = pd.DataFrame(j["hourly"])
    frames.append(df)
    v = df["sea_level_height_msl"]
    print(y, len(df), j["latitude"], j["longitude"], "missing %.3f" % v.isna().mean(), "sd %.3f min %.2f max %.2f" % (v.std(), v.min(), v.max()), flush=True)
    time.sleep(1)
pd.concat(frames, ignore_index=True).to_csv(f"data/sealevel_{st.SITE}.csv", index=False)

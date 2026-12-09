"""Clear-sky Sentinel-2 composites (2021-2025) for every beach of out/beaches.json: median green, near-infrared and
short-wave infrared reflectance at 10 m from up to 12 scenes with little cloud. Earth Search catalogue, anonymous.
Writes data/reg/<id>.npz. Also (argument 'waves') the ERA5 wave records at seven points along the coast."""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".TIF,.tif", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="0.5",
                  GDAL_HTTP_TIMEOUT="15", GDAL_HTTP_CONNECTTIMEOUT="6", VSI_CACHE="TRUE", AWS_NO_SIGN_REQUEST="YES")

WAVE_POINTS = [(38.5, 128.8), (38.0, 128.9), (37.5, 129.5), (37.0, 129.7), (36.5, 129.7), (36.0, 129.8), (35.5, 129.6)]


def waves():
    import requests, pandas as pd
    os.makedirs("data/waves", exist_ok=True)
    for la, lo in WAVE_POINTS:
        fn = "data/waves/era5_%.1f_%.1f.csv" % (la, lo)
        if os.path.exists(fn):
            continue
        frames = []
        for y0 in range(1984, 2026, 3):
            for attempt in range(5):
                r = requests.get("https://marine-api.open-meteo.com/v1/marine", timeout=120, params=dict(latitude=la, longitude=lo, hourly="wave_height,wave_direction,wave_period,wave_peak_period",
                                 models="era5_ocean", start_date=f"{y0}-01-01", end_date=f"{min(y0 + 2, 2025)}-12-31", timezone="GMT"))
                if r.status_code == 200:
                    break
                time.sleep(25)
            j = r.json(); frames.append(pd.DataFrame(j["hourly"])); time.sleep(2)
        df = pd.concat(frames, ignore_index=True); df.to_csv(fn, index=False)
        print("waves", la, lo, "-> grid", j["latitude"], j["longitude"], "| rows", len(df), "| missing %.3f | mean Hs %.2f" % (df["wave_height"].isna().mean(), df["wave_height"].mean()), flush=True)


def one(b):
    import rasterio, pystac_client
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    from pyproj import Transformer
    fn = f"data/reg/{b['id']}.npz"
    if os.path.exists(fn):
        return "have"
    win = b["window"]; W, H = int((win[2] - win[0]) / 10), int((win[3] - win[1]) / 10)
    ti = Transformer.from_crs(32652, 4326, always_xy=True)
    lo0, la0 = ti.transform(win[0], win[1]); lo1, la1 = ti.transform(win[2], win[3])
    try:
        cat = pystac_client.Client.open("https://earth-search.aws.element84.com/v1")
        items = list(cat.search(collections=["sentinel-2-l2a"], bbox=[lo0, la0, lo1, la1], datetime="2021-01-01/2025-12-31", query={"eo:cloud_cover": {"lt": 8}}, max_items=400).items())
    except Exception as e:
        return "err-search:" + str(e)[:60]
    items = [it for it in items if it.properties.get("proj:epsg", 32652) in (32652, None) or True]
    tiles = {}
    for it in items:
        tiles.setdefault(it.properties.get("grid:code", "?"), []).append(it)
    if not tiles:
        return "none"
    items = max(tiles.values(), key=len)
    best = {}
    for it in items:
        k = it.properties["datetime"][:13]; key = (str(it.properties.get("s2:processing_baseline", "")), it.id)
        if k not in best or key > best[k][0]:
            best[k] = (key, it)
    items = sorted((v[1] for v in best.values()), key=lambda it: it.properties["datetime"])
    items = items[:: max(1, len(items) // 14)][:14]
    G, N, S, dates = [], [], [], []
    for it in items:
        try:
            arr = {}
            for band, rs in (("green", Resampling.nearest), ("nir", Resampling.nearest), ("swir16", Resampling.bilinear), ("scl", Resampling.nearest)):
                with rasterio.open(it.assets[band].href) as src:
                    if src.crs.to_epsg() != 32652:
                        raise RuntimeError("crs %s" % src.crs.to_epsg())
                    w = from_bounds(*win, transform=src.transform).round_offsets().round_lengths()
                    arr[band] = src.read(1, window=w, out_shape=(H, W), resampling=rs, boundless=True, fill_value=0)
            p = it.properties; bl = str(p.get("s2:processing_baseline", ""))
            off = 1000.0 if (bl >= "04.00" and not p.get("earthsearch:boa_offset_applied", False)) else 0.0
            bad = np.isin(arr["scl"], (0, 1, 3, 8, 9, 10)) | (arr["green"] == 0)
            if bad.mean() > 0.2:
                continue
            f = lambda a: np.where(bad, np.nan, (a.astype(np.float32) - off) / 1e4)
            G.append(f(arr["green"])); N.append(f(arr["nir"])); S.append(f(arr["swir16"])); dates.append(p["datetime"][:10])
        except Exception as e:
            continue
        if len(G) >= 12:
            break
    if len(G) < 4:
        return "few:%d" % len(G)
    np.savez_compressed(fn, green=np.nanmedian(G, axis=0), nir=np.nanmedian(N, axis=0), swir=np.nanmedian(S, axis=0), transform=np.array([10.0, 0.0, win[0], 0.0, -10.0, win[3]]), dates=np.array(dates))
    return "ok:%d" % len(G)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "waves":
        waves(); sys.exit()
    os.makedirs("data/reg", exist_ok=True)
    B = json.load(open("out/beaches.json")); t0 = time.time()
    with ThreadPoolExecutor(12) as ex:
        res = list(ex.map(one, B))
    from collections import Counter
    print(Counter(r.split(":")[0] for r in res), [(b["id"], r) for b, r in zip(B, res) if not r.startswith(("ok", "have"))][:20], "seconds", round(time.time() - t0))

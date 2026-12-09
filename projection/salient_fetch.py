"""Sentinel-2 scenes of every year 2017-2026 for the beaches with shore-parallel structures (salient_sites.SITES):
up to 10 scenes a year with the least cloud, window of out/beaches.json, green / near-infrared / short-wave infrared
as reflectance x 10000 (int16, -1 = masked). Earth Search catalogue, anonymous. Writes data/salient/<id>_<year>.npz."""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".TIF,.tif", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="0.5",
                  GDAL_HTTP_TIMEOUT="15", GDAL_HTTP_CONNECTTIMEOUT="6", VSI_CACHE="TRUE", AWS_NO_SIGN_REQUEST="YES")
SITES = ["B024", "B027", "B039", "B059", "B078", "B101", "B109", "B015", "B075"]
YEARS = range(2017, 2027)
NMAX = 10


def one(job):
    import rasterio, pystac_client
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    from pyproj import Transformer
    b, year = job
    fn = f"data/salient/{b['id']}_{year}.npz"
    if os.path.exists(fn):
        return "have"
    win = b["window"]; W, H = int((win[2] - win[0]) / 10), int((win[3] - win[1]) / 10)
    ti = Transformer.from_crs(32652, 4326, always_xy=True)
    lo0, la0 = ti.transform(win[0], win[1]); lo1, la1 = ti.transform(win[2], win[3])
    items = None
    for attempt in range(4):
        try:
            cat = pystac_client.Client.open("https://earth-search.aws.element84.com/v1")
            items = list(cat.search(collections=["sentinel-2-l2a"], bbox=[lo0, la0, lo1, la1], datetime=f"{year}-01-01/{year}-12-31", query={"eo:cloud_cover": {"lt": 30}}, max_items=300).items())
            break
        except Exception as e:
            time.sleep(3 + 3 * attempt)
    if items is None:
        return "err-search"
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
    items = sorted((v[1] for v in best.values()), key=lambda it: it.properties.get("eo:cloud_cover", 100.0))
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
            off = 1000 if (bl >= "04.00" and not p.get("earthsearch:boa_offset_applied", False)) else 0
            bad = np.isin(arr["scl"], (0, 1, 3, 8, 9, 10)) | (arr["green"] == 0)
            if bad.mean() > 0.05:
                continue
            f = lambda a: np.where(bad, -1, np.clip(a.astype(np.int32) - off, 0, 32000)).astype(np.int16)
            G.append(f(arr["green"])); N.append(f(arr["nir"])); S.append(f(arr["swir16"])); dates.append(p["datetime"][:10])
        except Exception as e:
            continue
        if len(G) >= NMAX:
            break
    if len(G) < 3:
        return "few:%d" % len(G)
    np.savez_compressed(fn, green=np.array(G), nir=np.array(N), swir=np.array(S), transform=np.array([10.0, 0.0, win[0], 0.0, -10.0, win[3]]), dates=np.array(dates))
    return "ok:%d" % len(G)


if __name__ == "__main__":
    os.makedirs("data/salient", exist_ok=True)
    B = {b["id"]: b for b in json.load(open("out/beaches.json"))}
    jobs = [(B[s], y) for s in SITES for y in YEARS]; t0 = time.time()
    with ThreadPoolExecutor(14) as ex:
        res = list(ex.map(one, jobs))
    from collections import Counter
    print(Counter(r.split(":")[0] for r in res), [(j[0]["id"], j[1], r) for j, r in zip(jobs, res) if not r.startswith(("ok:10", "have"))], "seconds", round(time.time() - t0))

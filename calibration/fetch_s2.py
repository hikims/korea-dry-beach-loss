"""Download the site window of every Sentinel-2 Level-2A scene (2017-2025) from the Earth Search catalogue
(Element 84, cloud-optimised GeoTIFFs in the AWS open-data bucket, anonymous access). One npz per scene in
data/s2_<site>/: green and near-infrared at 10 m, short-wave infrared and the scene classification resampled to
the 10 m grid. Run with COAST_SITE=mangsang.

The Planetary Computer copy (which also holds 2015-2016) was not reachable when this was written (2026-12-06);
the Earth Search collection sentinel-2-l2a starts in 2017 for this tile."""
import os, sys, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".TIF,.tif",
                  GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="0.5", GDAL_HTTP_TIMEOUT="15", GDAL_HTTP_CONNECTTIMEOUT="6",
                  VSI_CACHE="TRUE", AWS_NO_SIGN_REQUEST="YES")
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
import pystac_client
import sitecfg as st

MAXCLOUD = float(sys.argv[1]) if len(sys.argv) > 1 else 70.0
W, H = int((st.WINDOW[2] - st.WINDOW[0]) / 10), int((st.WINDOW[3] - st.WINDOW[1]) / 10)


def search():
    cat = pystac_client.Client.open("https://earth-search.aws.element84.com/v1")
    best = {}
    for y in range(2017, 2026):
        s = cat.search(collections=["sentinel-2-l2a"], bbox=st.BBOX_LL, datetime=f"{y}-01-01/{y}-12-31",
                       query={"grid:code": {"eq": "MGRS-" + st.C["tile"]}})
        got = list(s.items())
        for it in got:                       # one item per sensing time: keep the latest processing baseline
            k = it.properties["datetime"][:13]
            key = (str(it.properties.get("s2:processing_baseline", "")), it.id)
            if k not in best or key > best[k][0]:
                best[k] = (key, it)
        print(y, len(got), flush=True)
    items = [v[1] for v in best.values()]
    return [it for it in items if it.properties.get("eo:cloud_cover", 100.0) < MAXCLOUD]


def read(it, band, resampling):
    with rasterio.open(it.assets[band].href) as src:
        if src.crs.to_epsg() != st.EPSG:
            raise RuntimeError("crs")
        w = from_bounds(*st.WINDOW, transform=src.transform).round_offsets().round_lengths()
        return src.read(1, window=w, out_shape=(H, W), resampling=resampling, boundless=True, fill_value=0)


def fetch(it):
    fn = f"{st.IMG}/{it.id}.npz"
    if os.path.exists(fn):
        return "have"
    err = ""
    for attempt in range(4):
        try:
            a = dict(B03=read(it, "green", Resampling.nearest), B08=read(it, "nir", Resampling.nearest),
                     B11=read(it, "swir16", Resampling.bilinear), SCL=read(it, "scl", Resampling.nearest))
            p = it.properties
            bl = str(p.get("s2:processing_baseline", ""))
            # digital-number offset still present in the file (reflectance = (DN - offset) / 10000)
            off = 1000.0 if (bl >= "04.00" and not p.get("earthsearch:boa_offset_applied", False)) else 0.0
            np.savez_compressed(fn, **a, transform=np.array([10.0, 0.0, st.WINDOW[0], 0.0, -10.0, st.WINDOW[3]]),
                                datetime=p["datetime"], platform=p.get("platform", ""), cloud=p.get("eo:cloud_cover", -1.0),
                                baseline=bl, boa_offset=off, sun_elev=p.get("view:sun_elevation", -1.0),
                                sun_azimuth=p.get("view:sun_azimuth", -1.0))
            return "ok"
        except Exception as e:
            err = str(e)[:80]
            time.sleep(1 + 2 * attempt)
    return "err:" + err


if __name__ == "__main__":
    t0 = time.time()
    items = search()
    print("scenes", len(items), flush=True)
    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(fetch, items))
    print(Counter(r.split(":")[0] for r in res))
    print([r for r in res if r.startswith("err")][:5])
    print("seconds", round(time.time() - t0, 1))

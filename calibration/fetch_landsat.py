"""Download the site window of every Landsat Collection 2 Level-2 scene (1984-2025) from the Microsoft
Planetary Computer (anonymous access). One small npz per scene in data/landsat/."""
import os, sys, json, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import rasterio
from rasterio.windows import from_bounds
import pystac_client
import planetary_computer
import sitecfg as st

os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".TIF,.tif",
                  GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2", VSI_CACHE="TRUE")
OUT = "data/landsat"
BANDS = ("green", "nir08", "swir16", "qa_pixel")
MAXCLOUD = float(sys.argv[1]) if len(sys.argv) > 1 else 70.0


def search():
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")
    items = []
    for y0 in range(1984, 2026, 3):
        s = cat.search(collections=["landsat-c2-l2"], bbox=st.BBOX_LL, datetime=f"{y0}-01-01/{min(y0 + 2, 2025)}-12-31",
                       query={"eo:cloud_cover": {"lt": MAXCLOUD}})
        got = list(s.items())
        items += got
        print(y0, len(got), flush=True)
    return items


def fetch(it):
    fn = f"{OUT}/{it.id}.npz"
    if os.path.exists(fn):
        return "have"
    try:
        arrs, tr = {}, None
        for b in BANDS:
            if b not in it.assets:
                return "noband"
            href = planetary_computer.sign(it.assets[b].href)
            with rasterio.open(href) as src:
                if src.crs.to_epsg() != st.EPSG:
                    return "crs%s" % src.crs.to_epsg()
                w = from_bounds(*st.WINDOW, transform=src.transform).round_offsets().round_lengths()
                arrs[b] = src.read(1, window=w, boundless=True, fill_value=0)
                tr = src.window_transform(w)
        p = it.properties
        np.savez_compressed(fn, **arrs, transform=np.array(tr)[:6], datetime=p["datetime"], platform=p["platform"],
                            cloud=p.get("eo:cloud_cover", -1.0), sun_elev=p.get("view:sun_elevation", -1.0),
                            row=p.get("landsat:wrs_row", ""), path=p.get("landsat:wrs_path", ""),
                            tier=p.get("landsat:collection_category", ""))
        return "ok"
    except Exception as e:
        return "err:" + str(e)[:80]


if __name__ == "__main__":
    t0 = time.time()
    items = search()
    print("scenes", len(items), flush=True)
    with ThreadPoolExecutor(12) as ex:
        res = list(ex.map(fetch, items))
    from collections import Counter
    print(Counter(r.split(":")[0] for r in res))
    print([r for r in res if r.startswith("err")][:5])
    print("seconds", round(time.time() - t0, 1))

"""East Coast beach inventory from OpenStreetMap (natural=beach and natural=sand polygons, names from the polygons
and from leisure=beach_resort points). Polygons closer than 120 m are merged into one beach. Coordinates UTM 52N.
Sand polygons far from the sea are removed later, when no waterline is found next to them (reg_geometry.py)."""
import json
import numpy as np
from shapely.geometry import Polygon, Point, mapping
from shapely.ops import unary_union
from pyproj import Transformer

LAT_MIN = 35.20                     # north of Gijang (Busan): the south-facing Busan beaches are left out
tf = Transformer.from_crs(4326, 32652, always_xy=True); ti = Transformer.from_crs(32652, 4326, always_xy=True)
polys, names = [], []
for f, kind in (("beaches_east", "beach"), ("sand_east", "sand")):
    for x in json.load(open(f"data/osm/{f}.json"))["elements"]:
        rings = [x["geometry"]] if x["type"] == "way" and "geometry" in x else [m["geometry"] for m in x.get("members", []) if m.get("role") == "outer" and "geometry" in m]
        for g in rings:
            if len(g) < 4:
                continue
            p = Polygon([tf.transform(q["lon"], q["lat"]) for q in g]).buffer(0)
            if p.area > 0:
                polys.append((p, kind)); nm = x.get("tags", {}).get("name", "")
                if nm:
                    names.append((nm, p.centroid.x, p.centroid.y, 2))
for x in json.load(open("data/osm/resort_east.json"))["elements"]:
    nm = x.get("tags", {}).get("name", ""); c = x if x["type"] == "node" else x.get("center", {})
    if nm and "lat" in c and any(k in nm for k in ("해수욕장", "해변", "Beach", "beach")):
        names.append((nm, *tf.transform(c["lon"], c["lat"]), 1))
merged = unary_union([p.buffer(60.0) for p, _ in polys])
parts = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
allp = unary_union([p for p, _ in polys])
out = []
for part in parts:
    core = part.intersection(allp)
    if core.area < 4000.0:
        continue
    lon, lat = ti.transform(core.centroid.x, core.centroid.y)
    if lat < LAT_MIN:
        continue
    best = None
    for nm, x, y, pri in names:
        dist = part.distance(Point(x, y))
        if dist < 300.0 and (best is None or (dist, -pri) < best[:2]):
            best = (dist, -pri, nm)
    kinds = sorted({k for p, k in polys if p.intersects(part)})
    b = part.bounds
    out.append(dict(name=best[2] if best else "", lat=round(lat, 4), lon=round(lon, 4), area_m2=round(core.area), kinds=kinds,
                    window=[float(np.floor((b[0] - 350) / 10) * 10), float(np.floor((b[1] - 350) / 10) * 10), float(np.ceil((b[2] + 350) / 10) * 10), float(np.ceil((b[3] + 350) / 10) * 10)],
                    polygon=mapping(core)))
# named beach points with no polygon nearby: a search window around the point, the sandy shore is found from the images
for nm, x, y, pri in names:
    if pri != 1 or merged.distance(Point(x, y)) < 400.0:
        continue
    if any(np.hypot(x - r.get("px", 1e12), y - r.get("py", 1e12)) < 700.0 for r in out):
        continue
    lon, lat = ti.transform(x, y)
    if lat < LAT_MIN:
        continue
    out.append(dict(name=nm, lat=round(lat, 4), lon=round(lon, 4), area_m2=0, kinds=["point"], px=x, py=y,
                    window=[float(np.floor((x - 900) / 10) * 10), float(np.floor((y - 900) / 10) * 10), float(np.ceil((x + 900) / 10) * 10), float(np.ceil((y + 900) / 10) * 10)], polygon=None))
out.sort(key=lambda r: -r["lat"])
for i, r in enumerate(out):
    r["id"] = "B%03d" % i
json.dump(out, open("out/beaches.json", "w"), ensure_ascii=False)
print("beaches", len(out), "| named", sum(1 for r in out if r["name"]), "| with a natural=beach polygon", sum(1 for r in out if "beach" in r["kinds"]))
wpx = [((r["window"][2] - r["window"][0]) / 10, (r["window"][3] - r["window"][1]) / 10) for r in out]
print("window size px: median", np.median(wpx, axis=0), "max", np.max(wpx, axis=0), "| total Mpx", round(sum(a * b for a, b in wpx) / 1e6, 1))
print([r["name"] or "-" for r in out])

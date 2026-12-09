"""Collision check for the manuscript figures: text against text, and text against drawn lines and outlines.

    from figcheck import collisions, report
    fig = ...                      # finished figure, before save()
    hits = collisions(fig)         # list of (text, other, kind)
    report(hits)                   # prints them; returns the number of hits

What is checked (in display coordinates, after fig.canvas.draw()):
  * every visible, non-empty Text (labels, annotations, tick labels, legend entries), padded by `pad_pt` points;
  * against every other such text (bounding boxes intersect);
  * against every visible Line2D (its polyline, markers ignored), every visible Patch with an edge (arrows, outlines,
    spines) and every LineCollection segment.
Not checked: filled areas without an edge (sea, sand, image pixels): text may sit on a fill.  A text's own bbox patch
and patches listed in `ignore` are skipped.  The check is geometric only: look at the rendered figure as well.
"""
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text


def _texts(fig):
    out = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        ax = t.axes
        if ax is not None and not ax.get_visible():
            continue
        out.append(t)
    return out


def _seg_hits_rect(p, q, r):
    """Liang-Barsky: does segment p-q intersect rectangle r = (x0, y0, x1, y1)?"""
    x0, y0, x1, y1 = r
    dx, dy = q[0] - p[0], q[1] - p[1]
    t0, t1 = 0.0, 1.0
    for pk, qk in ((-dx, p[0] - x0), (dx, x1 - p[0]), (-dy, p[1] - y0), (dy, y1 - p[1])):
        if pk == 0.0:
            if qk < 0.0:
                return False
        else:
            t = qk / pk
            if pk < 0.0:
                if t > t1:
                    return False
                t0 = max(t0, t)
            else:
                if t < t0:
                    return False
                t1 = min(t1, t)
    return t0 <= t1


def _polylines(fig, ignore):
    """Yield (artist, array of display points) for every stroked line-like artist."""
    for ln in fig.findobj(Line2D):
        if ln in ignore or not ln.get_visible() or ln.get_linestyle() in ("None", "none", "", " ") or ln.get_linewidth() == 0:
            continue
        xy = ln.get_transform().transform(np.asarray(ln.get_xydata(), float))
        xy = xy[np.all(np.isfinite(xy), axis=1)]
        if len(xy) >= 2:
            yield ln, xy
    text_patches = {t.get_bbox_patch() for t in _texts(fig) if t.get_bbox_patch() is not None}
    for pa in fig.findobj(Patch):
        if pa in ignore or pa in text_patches or not pa.get_visible() or pa is fig.patch:
            continue
        if pa.axes is not None and pa is pa.axes.patch:
            continue
        ec = pa.get_edgecolor()
        if pa.get_linewidth() == 0 or ec is None or (len(ec) == 4 and ec[3] == 0):
            continue
        path = pa.get_transform().transform_path(pa.get_path())
        for poly in path.to_polygons(closed_only=False):
            if len(poly) >= 2:
                yield pa, np.asarray(poly)
    for lc in fig.findobj(LineCollection):
        if lc in ignore or not lc.get_visible():
            continue
        tr = lc.get_transform()
        for seg in lc.get_segments():
            seg = tr.transform(np.asarray(seg, float))
            if len(seg) >= 2:
                yield lc, seg


def collisions(fig, pad_pt=1.0, ignore=(), text_ignore=()):
    """Return a list of (text, other, kind) with kind 'text' or 'line'."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    pad = pad_pt * fig.dpi / 72.0
    ignore = set(ignore)
    texts = [t for t in _texts(fig) if t not in set(text_ignore)]
    boxes = []
    for t in texts:
        bb = t.get_window_extent(rend)
        boxes.append((bb.x0 - pad, bb.y0 - pad, bb.x1 + pad, bb.y1 + pad))
    hits = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            a, b = boxes[i], boxes[j]
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                hits.append((texts[i], texts[j], "text"))
    lines = list(_polylines(fig, ignore))
    for t, r in zip(texts, boxes):
        for art, xy in lines:
            lo, hi = xy.min(axis=0), xy.max(axis=0)
            if hi[0] < r[0] or lo[0] > r[2] or hi[1] < r[1] or lo[1] > r[3]:
                continue
            if any(_seg_hits_rect(xy[k], xy[k + 1], r) for k in range(len(xy) - 1)):
                hits.append((t, art, "line"))
                break
    return hits


def _name(a):
    if isinstance(a, Text):
        return "text %r" % a.get_text()[:60]
    lab = a.get_label() if hasattr(a, "get_label") else ""
    return "%s%s" % (type(a).__name__, (" %r" % lab) if lab and not lab.startswith("_") else "")


def report(hits, title=""):
    print("collision check%s: %d hit(s)" % ((" (" + title + ")") if title else "", len(hits)))
    for t, o, kind in hits:
        print("   %-5s %s  <->  %s" % (kind, _name(t), _name(o)))
    return len(hits)

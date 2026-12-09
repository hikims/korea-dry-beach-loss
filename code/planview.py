"""Plan-view rendering of the beach (shared by make_erosion_images.py and make_figures_shelter.py).
Plotting only: the shoreline positions come from the C++ drivers (cpp/bin/code_*)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from PIL import Image

meta = json.load(open("out/params.json"))
p, Y0, W0, W_CRIT = meta["params"], meta["YEAR0"], meta["W_MAIN"], meta["W_CRIT"]
b, N, L = p["b_centred"], p["N"], p["L"]
dy = L / N
yc = (np.arange(N) + 0.5) * dy
KFAC = [0.25, 1.0, 4.0]
XMIN, XMAX = -W0 - 22.0, 42.0
plt.rcParams.update({"font.size": 9, "savefig.bbox": "tight", "savefig.dpi": 200, "legend.frameon": False})

C_LAND = np.array([0.52, 0.60, 0.42])
C_SAND = np.array([0.93, 0.85, 0.63])
C_WET = np.array([0.80, 0.71, 0.50])
C_SHAL = np.array([0.72, 0.89, 0.92])
C_DEEP = np.array([0.08, 0.36, 0.55])
C_ERO = np.array([0.90, 0.62, 0.60])               # tint of the sea that covers former beach
_yy = np.linspace(0.0, L, 1000)
_xx = np.linspace(XMIN, XMAX, 420)


def plan_image(S):
    """RGB image of the beach in plan view for cell-mean shoreline positions S (0 = initial mean shoreline)."""
    Sf = np.interp(_yy, yc, S)
    Sf = np.maximum(Sf, -W0)                         # the sea stops at the wall
    dist = _xx[:, None] - Sf[None, :]                # > 0 seaward of the shoreline
    sea = C_SHAL + (C_DEEP - C_SHAL) * (np.clip(dist / 55.0, 0.0, 1.0) ** 0.7)[..., None]
    img = np.where((dist > 0)[..., None], sea, C_SAND)
    img = np.where(((dist <= 0) & (dist > -3.0))[..., None], C_WET, img)          # wet sand
    lost = (dist > 0) & (_xx[:, None] < 0.0)                                      # sea where sand used to be
    img = np.where(lost[..., None], 0.35 * img + 0.65 * C_ERO, img)
    img = np.where((np.abs(dist) < 0.7)[..., None], 1.0, img)                     # swash line
    img = np.where((_xx[:, None] < -W0)[..., None] & np.ones_like(dist, bool)[..., None], C_LAND, img)
    return img, Sf


def draw(ax, S, label=None, xlabel=True, ylabel=True):
    img, Sf = plan_image(S)
    ax.imshow(img, extent=[0, L, XMIN, XMAX], origin="lower", aspect="auto", interpolation="bilinear")
    ax.axhline(0.0, color="k", lw=0.8, ls=(0, (4, 3)))                            # initial shoreline
    ax.axhline(-W0, color="0.15", lw=2.0)                                         # wall in front of the hinterland
    for y0 in (-45.0, L):
        ax.add_patch(Rectangle((y0, XMIN), 45.0, XMAX - XMIN, color="0.35", lw=0))      # headlands
    narrow = (W0 + Sf) < W_CRIT
    if narrow.any():
        yn = np.where(narrow, _yy, np.nan)
        ax.plot(yn, np.full_like(yn, -W0), color="#d00000", lw=4.5, solid_capstyle="butt")
    ax.set_xlim(-45, L + 45)
    ax.set_ylim(XMIN, XMAX)
    ax.set_yticks([-W0, -30, 0, 30])
    if label:
        ax.text(0.012, 0.93, label, transform=ax.transAxes, va="top", ha="left", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    if xlabel:
        ax.set_xlabel("Alongshore position $y$ (m)")
    else:
        ax.tick_params(labelbottom=False)
    if ylabel:
        ax.set_ylabel("Cross-shore (m)")


LEGEND = [Patch(fc=C_SAND, ec="0.5", lw=0.5, label="beach"), Patch(fc=0.35 * C_SHAL + 0.65 * C_ERO, label="eroded"),
          Patch(fc=C_DEEP * 0.6 + C_SHAL * 0.4, label="sea"), Patch(fc=C_LAND, label="hinterland"),
          Patch(fc="0.35", label="headland"),
          Line2D([], [], color="k", lw=0.8, ls=(0, (4, 3)), label="initial shoreline"),
          Line2D([], [], color="#d00000", lw=4, label="width below %g m" % W_CRIT)]


def strip(frames, labels, name, single_prefix):
    """One figure with the frames stacked, plus each frame as its own single-panel image."""
    n = len(frames)
    fig, axs = plt.subplots(n, 1, figsize=(6.6, 1.45 * n + 0.75), sharex=True)
    for i, (ax, S, lab) in enumerate(zip(np.atleast_1d(axs), frames, labels)):
        draw(ax, S, lab, xlabel=(i == n - 1), ylabel=False)
    fig.supylabel("Cross-shore distance from the initial shoreline (m)", fontsize=9, x=0.02)
    fig.legend(handles=LEGEND, loc="upper center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, 1.0), columnspacing=1.2,
               handlelength=1.6)
    fig.subplots_adjust(hspace=0.08, top=1.0 - 0.6 / (1.45 * n + 0.75))
    fig.savefig(f"fig/{name}.pdf")
    fig.savefig(f"fig/{name}.png")
    plt.close(fig)
    for i, (S, lab) in enumerate(zip(frames, labels)):
        fig, ax = plt.subplots(figsize=(6.6, 2.5))
        draw(ax, S, lab)
        ax.legend(handles=LEGEND, loc="upper center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, 1.3))
        fig.savefig(f"fig/erosion_frames/{single_prefix}_{i + 1}.png")
        plt.close(fig)


def gif(frame_sets, labels_fn, name, duration):
    """frame_sets[k][i]: shoreline of row k in frame i. labels_fn(k, i) gives the row label."""
    nrow, nfr = len(frame_sets), len(frame_sets[0])
    fig, axs = plt.subplots(nrow, 1, figsize=(6.6, 1.45 * nrow + 0.75), sharex=True, dpi=110)
    axs = np.atleast_1d(axs)
    fig.supylabel("Cross-shore (m)", fontsize=9, x=0.02)
    fig.legend(handles=LEGEND, loc="upper center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, 1.0), columnspacing=1.2,
               handlelength=1.6)
    fig.subplots_adjust(hspace=0.08, top=1.0 - 0.6 / (1.45 * nrow + 0.75), left=0.1, right=0.98,
                        bottom=0.5 / (1.45 * nrow + 0.75))
    ims = []
    for i in range(nfr):
        for k, ax in enumerate(axs):
            ax.clear()
            draw(ax, frame_sets[k][i], labels_fn(k, i), xlabel=(k == nrow - 1), ylabel=False)
        fig.canvas.draw()
        ims.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    plt.close(fig)
    # one palette for all frames (taken from a frame in the middle of the storm), full frames without differencing
    ref = ims[min(len(ims) - 1, len(ims) // 3)].quantize(colors=220, method=Image.Quantize.MEDIANCUT)
    ims = [im.quantize(palette=ref, dither=Image.Dither.NONE) for im in ims]
    ims[0].save(f"fig/{name}.gif", save_all=True, append_images=ims[1:], duration=duration, loop=0, optimize=False,
                disposal=1)

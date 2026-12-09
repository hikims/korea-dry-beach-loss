"""Shared style of the manuscript figures: text and mathematics are typeset by LaTeX with the fonts of the paper.

The manuscript (elsarticle, preprint, 12pt) uses Computer Modern: T1-encoded text (cm-super SFRM fonts) and the
CMR/CMMI/CMSY/CMEX fonts for mathematics.  With text.usetex every label of a figure is set by LaTeX with the same
preamble, so the symbols in a figure look exactly like those in the text.  Figures are drawn at their printed size
(text width 390 pt = 5.40 in, captions in \\footnotesize = 10 pt), so the font sizes below are the printed sizes.

Usage:  from figstyle import plt, save, TEXTWIDTH_IN
"""
import os
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# Output folder: paper/figures, or the folder given in the environment variable FIG_OUT (used by checks that must
# not overwrite the figures of the manuscript).
OUT = os.environ.get("FIG_OUT") or os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

TEXTWIDTH_IN = 390.0 / 72.27          # \textwidth of elsarticle preprint 12pt
PREAMBLE = "\n".join([
    r"\usepackage[T1]{fontenc}",
    r"\usepackage{amsmath,amssymb,mathtools}",
    r"\newcommand{\dd}{\mathrm{d}}",
    r"\newcommand{\Seq}{S_{\mathrm{eq}}}",
    r"\newcommand{\LamG}{\Lambda_{G}}",
])

plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": PREAMBLE,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "font.size": 9.5,
    "axes.labelsize": 9.5,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "savefig.dpi": 600,
    "legend.frameon": False,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.2,
    "ps.usedistiller": None,
})


def save(fig, name, out=None, check=True, ignore=(), text_ignore=()):
    """Run the collision check, write name.pdf (vector, Type 1 fonts) and name.eps converted from that PDF, then
    close the figure.  Returns (pdf path, eps path, number of collisions).

    The EPS is produced by pdftops from the PDF so that both files hold the same drawing and the same embedded
    Type 1 fonts.  Neither format is given transparency: draw with opaque colours only.  `ignore` and `text_ignore`
    are passed to figcheck.collisions for contacts that are intended (list them explicitly, never by default)."""
    out = out or OUT
    os.makedirs(out, exist_ok=True)
    n_hits = 0
    if check:
        from figcheck import collisions, report
        n_hits = report(collisions(fig, ignore=ignore, text_ignore=text_ignore), name)
    pdf = os.path.join(out, name + ".pdf")
    eps = os.path.join(out, name + ".eps")
    fig.savefig(pdf)
    plt.close(fig)
    subprocess.run(["pdftops", "-eps", "-level3", pdf, eps], check=True)
    print("wrote", pdf, "and", eps)
    return pdf, eps, n_hits

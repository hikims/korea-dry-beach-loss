"""Plan-view images of the eroding beach and their dependence on alongshore diffusion (plotting only).

The shoreline runs are made by cpp/bin/code_erosion_frames, which writes out/erosion_frames.npz and
out/erosion_images.json. Reads out/params.json and out/erosion_frames.npz, writes
  fig/fig18_storm_sequence_planview      one oblique storm on a straight beach: before, peak, end, +10 d, +60 d, +365 d
  fig/fig19_storm_diffusion_planview     the same storm at its end for kappa x 0.25, 1, 4
  fig/fig20_recovery_diffusion_planview  60 days later for the same three diffusion strengths
  fig/fig21_century_planview             one ensemble member under the high scenario: 2025, 2045, 2065 and the day of first loss
  fig/fig22_firstloss_diffusion_planview that day for kappa x 0.25, 1, 4 (same waves, same sea level)
  fig/erosion_frames/*.png               every frame as a single-panel image
  fig/anim_storm_diffusion.gif           animation of the storm for the three diffusion strengths
  fig/anim_century_high.gif              animation of the century run (annual frames at the yearly minimum)
All images are vertically exaggerated (2 km alongshore against about 130 m cross-shore)."""
import json
import numpy as np

from planview import *      # meta, p, Y0, W0, W_CRIT, b, N, L, dy, yc, KFAC, strip, gif, draw

HOURS_PER_YEAR = 8766.0
fr = np.load("out/erosion_frames.npz")
KF = [float(f) for f in fr["kfac"]]
assert KF == KFAC

# ---------------------------------------------------------------- 1. one oblique storm on a straight beach
DT, T_PRE, t_peak, t_end = (float(fr[k]) for k in ("storm_dt", "storm_t_pre", "storm_t_peak", "storm_t_end"))
storm = {f: fr["storm"][k] for k, f in enumerate(KFAC)}         # hourly shoreline (ns, N)
ns = storm[1.0].shape[0]
at = lambda hours: min(int(round(hours / DT)) - 1, ns - 1)
times = [("before the storm", T_PRE - 6.0), ("storm peak", t_peak), ("storm end (+1.5 d)", t_end),
         ("10 days after", t_end + 240.0), ("60 days after", t_end + 1440.0), ("1 year after", t_end + 8766.0)]
strip([storm[1.0][at(h)] for _, h in times], [lab for lab, _ in times], "fig18_storm_sequence_planview", "storm_time")
klab = lambda f: r"diffusion $\times$ %g" % f
strip([storm[f][at(t_end)] for f in KFAC], [klab(f) + ", storm end" for f in KFAC],
      "fig19_storm_diffusion_planview", "storm_end_kappa")
strip([storm[f][at(t_end + 1440.0)] for f in KFAC], [klab(f) + ", 60 days after" for f in KFAC],
      "fig20_recovery_diffusion_planview", "storm_60d_kappa")
# animation: hourly through the storm, then stretching steps
hrs = np.concatenate([np.arange(T_PRE - 6.0, t_end, 3.0), t_end + np.geomspace(3.0, 8766.0, 48)])


def lab_storm(k, i):
    dt_d = (hrs[i] - t_peak) / 24.0
    return klab(KFAC[k]) + (", %+.1f d from the peak" % dt_d if abs(dt_d) < 10 else ", %+.0f d from the peak" % dt_d)


gif([[storm[f][at(h)] for h in hrs] for f in KFAC], lab_storm, "anim_storm_diffusion", 140)

# ---------------------------------------------------------------- 2. one ensemble member, high scenario
years = fr["century_years"]                  # (75, N): the narrowest moment of every year, kappa x 1
ymin_idx = fr["century_ymin_idx"]
loss = fr["century_loss"]                    # (3, N): kappa x 0.25, 1, 4 at the first loss of kappa x 1
i_loss = int(fr["century_i_loss"])
yr_of = lambda i: Y0 + (i + 1) * p["dtf"] / HOURS_PER_YEAR
sel = [0, 20, 40]
frames = [years[y] for y in sel] + [loss[1]]
labels = ["%d, narrowest day of the year" % (Y0 + y) for y in sel] + ["first loss, %.1f" % yr_of(i_loss)]
strip(frames, labels, "fig21_century_planview", "century")
strip([loss[k] for k in range(len(KFAC))], [klab(f) + ", %.1f" % yr_of(i_loss) for f in KFAC],
      "fig22_firstloss_diffusion_planview", "firstloss_kappa")
gif([list(years)], lambda k, i: "%d, narrowest day of the year" % (Y0 + i), "anim_century_high", 160)
print(json.dumps(json.load(open("out/erosion_images.json")), indent=1))

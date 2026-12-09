"""Wave forcing of the shoreline model from the ERA5 wave reanalysis.
Deep-water Hs, Tp and direction -> breaker height and angle by Snell's law and energy-flux conservation over
straight parallel contours (linear theory, shallow-water celerity at breaking)."""
import json
import numpy as np
import pandas as pd

G, GAMMA = 9.81, 0.78


def breaking(H0, T, a0, iters=30):
    """Breaker height [m] and angle [rad] from deep-water height, period and incidence angle a0 [rad]."""
    H0, T, a0 = np.asarray(H0, float), np.asarray(T, float), np.asarray(a0, float)
    C0 = G * T / (2 * np.pi)
    ok = (np.abs(a0) < np.radians(89.0)) & (H0 > 0.01)
    ca0 = np.where(ok, np.cos(a0), 1.0)
    ab = np.zeros_like(H0)
    Hb = np.zeros_like(H0)
    for _ in range(iters):
        Hb = (H0 ** 2 * 0.5 * C0 * ca0 / (np.sqrt(G / GAMMA) * np.cos(ab))) ** 0.4
        Cb = np.sqrt(G * Hb / GAMMA)
        ab = np.arcsin(np.clip(np.sin(a0) * Cb / C0, -0.99, 0.99))
    return np.where(ok, Hb, 0.0), np.where(ok, ab, 0.0)


def load(normal_az, dtf=3.0, csv="data/waves_era5.csv", start=None):
    """3-hourly model forcing. Returns dict with time (datetime64[h]), E = Hb^2/16 [m2], phi [rad] (positive when
    the waves travel towards increasing alongshore coordinate), and the deep-water
    series H0, T used for the set-up term of the observation operator."""
    df = pd.read_csv(csv, parse_dates=["time"])
    if start is not None:
        df = df[df["time"] >= pd.Timestamp(start)].reset_index(drop=True)
    H0 = df["wave_height"].to_numpy()
    T = df["wave_peak_period"].fillna(df["wave_period"] * 1.2).to_numpy()
    th = df["wave_direction"].to_numpy()
    a0 = np.radians((th - normal_az + 180.0) % 360.0 - 180.0)       # incidence angle from the seaward normal
    Hb, ab = breaking(H0, T, a0)
    E = Hb ** 2 / 16.0
    k = int(dtf)
    n = (len(E) // k) * k
    Em = E[:n].reshape(-1, k).mean(axis=1)
    ph = -(E[:n] * ab[:n]).reshape(-1, k).sum(axis=1) / np.maximum(E[:n].reshape(-1, k).sum(axis=1), 1e-12)
    t = df["time"].to_numpy()[:n:k].astype("datetime64[h]")
    return dict(time=t, E=np.maximum(Em, 1e-6), phi=ph, H0=H0[:n].reshape(-1, k).mean(axis=1), T=T[:n].reshape(-1, k).mean(axis=1))


if __name__ == "__main__":
    T_ = json.load(open("out/transects.json"))
    f = load(T_["normal_azimuth_deg"])
    Hs = 4 * np.sqrt(f["E"])
    print("normal azimuth", round(T_["normal_azimuth_deg"], 1))
    print("breaker Hs: mean %.2f median %.2f p99 %.2f max %.2f | share with E ~ 0: %.2f" % (Hs.mean(), np.median(Hs), np.quantile(Hs, .99), Hs.max(), (Hs < 0.05).mean()))
    w = f["E"] ** 1.25
    print("breaker angle (deg): energy-weighted mean %.2f sd %.2f | p1 %.1f p99 %.1f" % (np.degrees((w * f["phi"]).sum() / w.sum()),
          np.degrees(np.sqrt((w * (f["phi"] - (w * f["phi"]).sum() / w.sum()) ** 2).sum() / w.sum())), *np.degrees(np.quantile(f["phi"], [.01, .99]))))
    mon = f["time"].astype("datetime64[M]").astype(int) % 12
    print("monthly mean E^1.5 (x1000):", np.round([1000 * (f["E"][mon == m] ** 1.5).mean() for m in range(12)], 2))
    print("monthly weighted angle (deg):", np.round([np.degrees((w[mon == m] * f["phi"][mon == m]).sum() / w[mon == m].sum()) for m in range(12)], 1))
    yr = f["time"].astype("datetime64[Y]").astype(int) + 1970
    print("annual max breaker Hs:", np.round([Hs[yr == y].max() for y in range(1984, 2026)], 1))

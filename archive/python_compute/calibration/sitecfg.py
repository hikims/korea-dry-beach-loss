"""Sites of the calibration tests. The active site is chosen by the environment variable COAST_SITE
(default: gungchon). All map coordinates in UTM zone 52N (EPSG:32652), metres.
  gungchon : Gungchon - Wonpyeong - Chogok pocket beach, Samcheok; Landsat 1984-2025
  mangsang : Mangsang - Okgye beach between Okgye port and Daejin port, Donghae/Gangneung; Sentinel-2 2017-2025"""
import os

SITE = os.environ.get("COAST_SITE", "gungchon")
EPSG = 32652
SITES = {
    "gungchon": dict(
        name="Gungchon-Wonpyeong-Chogok", sensor="landsat",
        window=(523200.0, 4128600.0, 526400.0, 4131500.0),      # image window (xmin, ymin, xmax, ymax)
        bbox_ll=(129.262, 37.303, 129.298, 37.330),             # lon/lat box of the catalogue search
        end_a=(523810.0, 4130840.0), end_b=(525740.0, 4129190.0),   # ends of the sandy beach (s = 0 at end_a)
        end_names=("NW", "SE"), origin_name="Gungchon",
        wave_point=(37.5, 129.5), lat=37.31, lon=129.28,
        img="data/landsat", ref_pattern="data/landsat/LC0[89]*.npz", waves="data/waves_era5.csv",
        out="out", fig="fig", sds="out/sds_landsat.npz", pos_key="pos", forcing_start=None,
        regressors=("trend", "setup"),                          # linear part of the observation operator
        baselines={"trend": ("trend",), "setup": ("trend", "setup"), "seasonal_setup": ("trend", "setup", "cos", "sin"),
                   "sun_setup": ("trend", "setup", "sun")},
        periods=(("1984-01-01", "2002-01-01"), ("2002-01-01", "2010-01-01"), ("2010-01-01", "2026-01-01")),
        period_names=("calibration 1984–2001", "blind test 2002–2009", "after works 2010–2025")),
    "mangsang": dict(
        name="Mangsang-Okgye", sensor="s2",
        window=(503940.0, 4157520.0, 511020.0, 4165860.0),
        bbox_ll=(129.060, 37.580, 129.100, 37.620), tile="52SEG",
        end_a=(505620.0, 4163230.0), end_b=(509720.0, 4159450.0),
        end_names=("NW", "SE"), origin_name="Okgye port",
        # patches for image co-registration: (map box, band); fixed structures and land, away from the beach
        reg_patches=(((504750.0, 4163700.0, 505850.0, 4164500.0), "nir"),      # Okgye port
                     ((504750.0, 4163700.0, 505850.0, 4164500.0), "mndwi"),
                     ((509600.0, 4159200.0, 510400.0, 4159750.0), "mndwi"),    # Daejin harbour
                     ((506000.0, 4158000.0, 509000.0, 4160400.0), "mndwi")),   # land behind the beach
        wave_point=(37.5, 129.5), lat=37.60, lon=129.08,
        img="data/s2_mangsang", ref_pattern="data/s2_mangsang/*.npz", waves="data/waves_era5.csv",
        out="out_mangsang", fig="fig_mangsang", sds="out_mangsang/sds_s2.npz", pos_key="pos_reg",
        forcing_start=None, boot_block_years=0.25,
        # no trend term: a linear trend fitted on six years does not extrapolate (see README_KO.md)
        regressors=("setup",),
        baselines={"mean": (), "setup": ("setup",), "trend_setup": ("trend", "setup"), "sun_setup": ("setup", "sun")},
        # twin experiment: noise read from pairs of scenes at most 5 days apart, truth "weak" = fit to the real data
        twin_noise=dict(common=4.2, rotation=3.8, transect=7.4), twin_setup=-1.12, twin_weak=[-0.0013, -0.078, -0.028, 470.0],
        periods=(("2017-01-01", "2023-01-01"), ("2023-01-01", "2026-01-01"), None),
        period_names=("calibration 2017–2022", "blind test 2023–2025", None)),
}
C = SITES[SITE]
NAME, SENSOR, WINDOW, BBOX_LL, WAVE_POINT = C["name"], C["sensor"], C["window"], C["bbox_ll"], C["wave_point"]
END_NW, END_SE = C["end_a"], C["end_b"]
IMG, OUT, FIG, SDS, WAVES = C["img"], C["out"], C["fig"], C["sds"], C["waves"]
PIX = 30.0 if SENSOR == "landsat" else 10.0
for _d in (IMG, OUT, FIG):
    os.makedirs(_d, exist_ok=True)

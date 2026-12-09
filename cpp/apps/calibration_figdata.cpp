// All computations behind the figure scripts (make_figures.py for gungchon, make_figures_s2.py for mangsang):
// modes of observations and hindcast, heat maps, regressions, monthly/annual/quarterly aggregates, the full-length
// model run for the rotation time series, bootstrap ratios. The scripts only load <out>/figdata.npz and plot.
//   calibration_figdata [--site NAME]
// Reads <out>/calibration_base.*, <out>/uncertainty.*, <sds>; writes <out>/figdata.npz.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <set>
#include <string>

#include "coast/calibration/common.hpp"
#include "coast/calibration/site.hpp"
#include "coast/stats.hpp"
#include "coast/waves.hpp"

using namespace coast;
using namespace coast::cal;

namespace {
using Vec = std::vector<double>;
const double NaN = std::nan("");

Vec col_nanmedian(const Mat2& X, const std::vector<uint8_t>& rows) {
  Vec o(X.dim(1));
  for (size_t j = 0; j < X.dim(1); ++j) {
    Vec c;
    for (size_t i = 0; i < X.dim(0); ++i)
      if (rows[i]) c.push_back(X(i, j));
    o[j] = nanmedian(c);
  }
  return o;
}
double nanmax(const Vec& v) {
  double m = -HUGE_VAL;
  for (double x : v)
    if (!std::isnan(x)) m = std::max(m, x);
  return m;
}
double nanmin(const Vec& v) {
  double m = HUGE_VAL;
  for (double x : v)
    if (!std::isnan(x)) m = std::min(m, x);
  return m;
}
// np.nanstd: NaN replaced by 0 in the pairwise sums, divided by the count of valid values
double nanstd_np(const Vec& v) {
  const double m = nanmean_flat(v);
  Vec d(v.size());
  size_t n = 0;
  for (size_t i = 0; i < v.size(); ++i) {
    if (std::isnan(v[i])) { d[i] = 0.0; continue; }
    d[i] = (v[i] - m) * (v[i] - m);
    ++n;
  }
  return std::sqrt(np_sum(d) / double(n));
}
std::vector<uint8_t> finite(const Vec& v) {
  std::vector<uint8_t> m(v.size());
  for (size_t i = 0; i < v.size(); ++i) m[i] = std::isfinite(v[i]);
  return m;
}
void add_mask(Npz& z, const std::string& k, const std::vector<uint8_t>& m) {
  std::vector<uint8_t> b(m.begin(), m.end());
  z.add_raw(k, "|b1", 1, {b.size()}, reinterpret_cast<const char*>(b.data()), b.size());
}
void add_int(Npz& z, const std::string& k, const std::vector<int64_t>& v) { z.add(k, v); }
// (slope, intercept, r) of y on x over the mask
Vec regress(const Vec& x, const Vec& y, const std::vector<uint8_t>& m) {
  auto xs = select(x, m), ys = select(y, m);
  auto p = polyfit_line(xs, ys);
  return {p.first, p.second, np_corr(xs, ys)};
}
// bootstrap quantiles of parameter / idealised value, and best / idealised
void boot_ratios(Npz& z, const Mat2& boot, const Vec& theta) {
  const double ideal[4] = {-0.009, -0.2, -0.13, 5000.0};
  Mat2 q({4, 5});
  Vec best(4);
  for (int i = 0; i < 4; ++i) {
    Vec b(boot.dim(0));
    for (size_t r = 0; r < b.size(); ++r) b[r] = boot(r, i) / ideal[i];
    const double qs[5] = {0.05, 0.25, 0.5, 0.75, 0.95};
    for (int k = 0; k < 5; ++k) q(i, k) = quantile(b, qs[k]);
    best[i] = theta[i] / ideal[i];
  }
  npz_add(z, "boot_ratio_q", q);
  z.add("best_ratio", best);
}
// spread of the change between scenes at most `days` apart (make_figures_s2.pair_noise)
std::pair<double, int64_t> pair_noise(const std::vector<int64_t>& t, const Vec& v, double days = 5.5) {
  Vec dd;
  for (size_t i = 0; i + 1 < t.size(); ++i) {
    const double a = double(t[i] - t[0]) / 24.0, b = double(t[i + 1] - t[0]) / 24.0;
    if (b - a <= days && std::isfinite(v[i] + v[i + 1])) dd.push_back(v[i + 1] - v[i]);
  }
  return {np_std(dd) / std::sqrt(2.0), (int64_t)dd.size()};
}
}  // namespace

int main(int argc, char** argv) {
  SiteCfg cfg = site_from_args(argc, argv);
  const Site S(cfg);
  const size_t nt = S.nt();
  const int N = S.N;
  Json cb = Json::load(cfg.path(cfg.out + "/calibration_base.json"));
  NpzMap cal = load_npz(cfg.path(cfg.out + "/calibration_base.npz"));
  NpzMap ub = load_npz(cfg.path(cfg.out + "/uncertainty.npz"));
  const Vec off0 = cal.at("off0").as<double>();
  const Mat2 pred = Mat2::from(cal.at("pred")), Sm = Mat2::from(cal.at("S"));
  Vec th;
  for (int k = 0; k < 5; ++k) th.push_back(cb.at("theta").at(NAMES[k]).num());
  auto [Ao, Ro] = S.modes(S.obs, &off0);
  auto [Ap, Rp] = S.modes(pred, &off0);
  std::vector<int64_t> yr(nt), mon(nt);
  Vec ty(nt);
  for (size_t i = 0; i < nt; ++i) {
    yr[i] = year_of(S.t[i]);
    mon[i] = month0_of(S.t[i]);
    ty[i] = 2000.0 + S.ty[i];
  }
  std::vector<uint8_t> winter(nt);
  for (size_t i = 0; i < nt; ++i) winter[i] = mon[i] >= 9 || mon[i] <= 2;

  Npz z;
  z.scalar("N", (int64_t)N);
  z.scalar("L", S.L);
  z.add("s", S.s);
  npz_add_hours(z, "t", S.t);
  z.add("ty", ty);
  add_int(z, "year", yr);
  add_int(z, "month", mon);
  z.add("w", S.w);
  add_mask(z, "m_cal", S.m_cal);
  add_mask(z, "m_val", S.m_val);
  add_mask(z, "m_post", S.m_post);
  add_mask(z, "winter", winter);
  z.add("Ao", Ao);
  z.add("Ro", Ro);
  z.add("Ap", Ap);
  z.add("Rp", Rp);
  boot_ratios(z, Mat2::from(ub.at("boot")), th);

  if (cfg.key == "gungchon") {
    std::vector<uint8_t> pre(nt);
    for (size_t i = 0; i < nt; ++i) pre[i] = S.t[i] < cfg.periods[2].t0;
    add_mask(z, "pre", pre);
    // c02: annual median of the observed waterline deviation
    std::vector<int64_t> years;
    for (int y = 1984; y < 2026; ++y) years.push_back(y);
    Mat2 dev = S.obs;
    for (size_t i = 0; i < nt; ++i)
      for (int j = 0; j < N; ++j) dev(i, j) = S.obs(i, j) - off0[j];
    Mat2 H({years.size(), (size_t)N}, NaN);
    for (size_t k = 0; k < years.size(); ++k) {
      std::vector<uint8_t> m(nt);
      for (size_t i = 0; i < nt; ++i) m[i] = yr[i] == years[k];
      if (count(m) >= 3) {
        auto r = col_nanmedian(dev, m);
        std::copy(r.begin(), r.end(), H.row(k));
      }
    }
    add_int(z, "c02_years", years);
    npz_add(z, "c02_H", H);
    z.scalar("c02_max_advance_m", nanmax(H.v));
    z.scalar("c02_max_retreat_m", nanmin(H.v));
    // c03: alongshore mean against the set-up scale
    std::vector<uint8_t> ok = mask_and(pre, finite(Ao));
    add_mask(z, "c03_ok", ok);
    z.add("c03_fit", regress(S.w, Ao, ok));  // slope, intercept, r
    {
      auto wk = select(S.w, ok);
      z.scalar("c03_wmax", *std::max_element(wk.begin(), wk.end()));
    }
    // c04: seasonal cycle after the set-up term, model and sun term
    const Json& bl = cb.at("baseline_linear");
    const double gs = bl.at("setup").at("setup").num(), gt = bl.at("setup").at("trend").num();
    const double hs = bl.at("sun_setup").at("sun").num();
    Vec res(nt), sun(nt);
    for (size_t i = 0; i < nt; ++i) res[i] = Ao[i] - gs * S.w[i] - gt * S.ty[i];
    const double rm = nanmean_flat(select(res, S.m_cal));
    for (auto& v : res) v -= rm;
    Vec Am = S.modes(Sm).first;
    const double am = nanmean_flat(select(Am, S.m_cal));
    for (auto& v : Am) v -= am;
    const auto& sr = S.reg.at("sun");
    for (size_t i = 0; i < nt; ++i) sun[i] = hs * sr[i];
    const double sm = np_mean(select(sun, S.m_cal));
    for (auto& v : sun) v -= sm;
    Vec mmA(12), mmS(12), mdR(12);
    for (int m = 0; m < 12; ++m) {
      std::vector<uint8_t> k(nt);
      for (size_t i = 0; i < nt; ++i) k[i] = ok[i] && mon[i] == m;
      mmA[m] = nanmean_flat(select(Am, k));
      mmS[m] = nanmean_flat(select(sun, k));
      mdR[m] = nanmedian(select(res, k));
    }
    z.add("c04_res", res);
    z.add("c04_Am", Am);
    z.add("c04_sun", sun);
    z.add("c04_model_monthly_mean", mmA);
    z.add("c04_sun_monthly_mean", mmS);
    z.add("c04_obs_monthly_median", mdR);
    // c07: annual means of the rotation
    std::vector<int64_t> ys;
    Vec ro, rp;
    for (int64_t y : years) {
      std::vector<uint8_t> m(nt);
      for (size_t i = 0; i < nt; ++i) m[i] = yr[i] == y && std::isfinite(Ro[i]) && std::isfinite(Rp[i]);
      if (count(m) >= 4) {
        ys.push_back(y);
        ro.push_back(np_mean(select(Ro, m)));
        rp.push_back(np_mean(select(Rp, m)));
      }
    }
    add_int(z, "c07_years", ys);
    z.add("c07_obs", ro);
    z.add("c07_model", rp);
    Vec rop, rpp, rpost;
    for (size_t k = 0; k < ys.size(); ++k) {
      if (ys[k] < 2010) { rop.push_back(ro[k]); rpp.push_back(rp[k]); }
      else rpost.push_back(ro[k]);
    }
    z.scalar("c07_sd_obs_annual_pre2010", np_std(rop));
    z.scalar("c07_sd_model_annual_pre2010", np_std(rpp));
    z.scalar("c07_r_annual_pre2010", np_corr(rop, rpp));
    z.add("c07_obs_annual_range_post", Vec{*std::min_element(rpost.begin(), rpost.end()), *std::max_element(rpost.begin(), rpost.end())});
    // c10: cost profile
    Json un = Json::load(cfg.path(cfg.out + "/uncertainty.json"));
    Vec K = un.at("profile_K_cerc").nums(), cost = un.at("profile_cost").nums(), lK(K.size());
    for (size_t k = 0; k < K.size(); ++k) lK[k] = std::log(K[k]);
    z.scalar("c10_cost_at_K02", interp(std::log(0.2), lK, cost));
  } else {
    // m02: image offsets of the co-registration
    NpzMap d = load_npz(cfg.path(cfg.sds));
    Vec dyv = d.at("dy").as<double>(), dxv = d.at("dx").as<double>(), ps = d.at("patch_spread").as<double>();
    std::vector<int64_t> ts = d.at("time").as<int64_t>(), mo(ts.size());
    for (size_t i = 0; i < ts.size(); ++i) mo[i] = month0_of(ts[i] >= 0 ? ts[i] / 3600 : -((-ts[i] + 3599) / 3600));
    add_int(z, "sds_month", mo);
    std::vector<uint8_t> okd = finite(dyv);
    Vec mmn(12);
    for (int m = 0; m < 12; ++m) {
      std::vector<uint8_t> k(ts.size());
      for (size_t i = 0; i < ts.size(); ++i) k[i] = okd[i] && mo[i] == m;
      mmn[m] = np_mean(select(dyv, k));
    }
    z.scalar("reg_n", (int64_t)count(okd));
    z.scalar("reg_sd_east", nanstd_np(dxv));
    z.scalar("reg_sd_north", nanstd_np(dyv));
    z.add("reg_monthly_mean_north", mmn);
    z.scalar("reg_patch_spread_median", nanmedian(ps));
    // m03: seasonal cycle after the set-up term, before and after co-registration
    const Site Sraw(cfg, "pos");
    auto after_setup = [&](const Site& Sx, Vec& A, Vec& R, Vec& res, double& g) {
      // transect means of the calibration scenes: np.nanmean_flat(where(m_cal, obs, nan), axis=0)
      Vec o(Sx.N), cnt(Sx.N, 0.0);
      for (size_t i = 0; i < Sx.nt(); ++i)
        for (int j = 0; j < Sx.N; ++j) {
          const double v = Sx.m_cal[i] ? Sx.obs(i, j) : NaN;
          const double a = std::isnan(v) ? 0.0 : v;
          o[j] = i == 0 ? a : o[j] + a;
          cnt[j] += std::isnan(v) ? 0 : 1;
        }
      for (int j = 0; j < Sx.N; ++j) o[j] /= cnt[j];
      auto ar = Sx.modes(Sx.obs, &o);
      A = ar.first;
      R = ar.second;
      std::vector<uint8_t> ok = finite(A);
      Vec a = select(A, ok), ww = select(Sx.w, ok);
      std::vector<double> X(2 * a.size());
      for (size_t i = 0; i < a.size(); ++i) { X[2 * i] = 1.0; X[2 * i + 1] = ww[i]; }
      auto b = lstsq(X, a, a.size(), 2);
      res.assign(A.size(), NaN);
      for (size_t i = 0, k = 0; i < A.size(); ++i)
        if (ok[i]) { res[i] = A[i] - std::fma(ww[k], b[1], 1.0 * b[0]); ++k; }
      g = b[1];
    };
    Vec A0, R0, res0, A1, R1, res1;
    double g0, g1;
    after_setup(Sraw, A0, R0, res0, g0);
    after_setup(S, A1, R1, res1, g1);
    Vec c0(12), c1(12);
    for (int m = 0; m < 12; ++m) {
      std::vector<uint8_t> k0(Sraw.nt()), k1(nt);
      for (size_t i = 0; i < Sraw.nt(); ++i) k0[i] = month0_of(Sraw.t[i]) == m;
      for (size_t i = 0; i < nt; ++i) k1[i] = mon[i] == m;
      c0[m] = nanmean_flat(select(res0, k0));
      c1[m] = nanmean_flat(select(res1, k1));
    }
    z.add("m03_monthly_raw", c0);
    z.add("m03_monthly_reg", c1);
    z.scalar("ba_setup_coef_raw", g0);
    z.scalar("ba_setup_coef_reg", g1);
    z.scalar("ba_sd_mean_raw", nanstd_np(A0));
    z.scalar("ba_sd_mean_reg", nanstd_np(A1));
    z.scalar("ba_sd_after_setup_raw", nanstd_np(res0));
    z.scalar("ba_sd_after_setup_reg", nanstd_np(res1));
    z.scalar("ba_pair_noise_mean_raw", pair_noise(Sraw.t, res0).first);
    z.scalar("ba_pair_noise_mean_reg", pair_noise(S.t, res1).first);
    z.scalar("ba_n_pairs", pair_noise(S.t, res1).second);
    z.scalar("ba_pair_noise_rot_raw", pair_noise(Sraw.t, R0).first);
    z.scalar("ba_pair_noise_rot_reg", pair_noise(S.t, R1).first);
    z.scalar("ba_sd_rot_reg", nanstd_np(R1));
    {
      auto f1 = finite(A1);
      z.scalar("ba_r_mean_setup_reg", np_corr(select(S.w, f1), select(A1, f1)));
    }
    // m04: half-yearly median deviation after the set-up term
    Vec hsv;
    for (int k = 0; k < 18; ++k) hsv.push_back(2017.0 + 0.5 * k);
    const double gsu = cb.at("linear").at("setup").num();
    Mat2 dev({nt, (size_t)N});
    for (size_t i = 0; i < nt; ++i)
      for (int j = 0; j < N; ++j) dev(i, j) = S.obs(i, j) - off0[j] - gsu * S.w[i];
    {
      Vec cal;
      for (size_t i = 0; i < nt; ++i)
        if (S.m_cal[i]) cal.insert(cal.end(), dev.row(i), dev.row(i) + N);
      const double dm = nanmean_flat(cal);
      for (auto& v : dev.v) v -= dm;
    }
    Mat2 H({hsv.size(), (size_t)N}, NaN);
    for (size_t k = 0; k < hsv.size(); ++k) {
      std::vector<uint8_t> m(nt);
      for (size_t i = 0; i < nt; ++i) m[i] = std::floor(ty[i] * 2.0) / 2.0 == hsv[k];
      if (count(m) >= 3) {
        auto r = col_nanmedian(dev, m);
        std::copy(r.begin(), r.end(), H.row(k));
      }
    }
    z.add("m04_half_years", hsv);
    npz_add(z, "m04_H", H);
    const double T_BOUND = 2000.0 + double((cfg.periods[1].t0 / 24) - days_from_civil(2000, 1, 1)) / 365.25;
    z.scalar("T_BOUND", T_BOUND);
    // m05: alongshore mean against the set-up scale
    std::vector<uint8_t> ok = finite(Ao);
    add_mask(z, "m05_ok", ok);
    z.add("m05_fit", regress(S.w, Ao, ok));
    {
      auto wk = select(S.w, ok);
      z.scalar("m05_wmax", *std::max_element(wk.begin(), wk.end()));
    }
    // m07: rotation time series of the full model run and quarterly means of the scenes
    Mat2 full = S.run(th, std::nullopt, true);
    const int64_t tkeep = parse_hours("2016-07-01");
    const int64_t t2000 = parse_hours("2000-01-01T00");
    const double smean = np_mean(S.s);
    Vec sc(N);
    for (int j = 0; j < N; ++j) sc[j] = (S.s[j] - smean) / S.L;
    const int nu = N - 2 * EDGE;
    std::vector<double> Au(2 * nu);
    for (int j = 0; j < nu; ++j) { Au[2 * j] = sc[EDGE + j]; Au[2 * j + 1] = 1.0; }
    Vec tfy, rot_full;
    for (size_t r = 0; r < full.dim(0); ++r) {
      const int64_t tf = S.ftime[0] + int64_t(r + 1) * int64_t(DTF * EVERY);
      if (tf < tkeep) continue;
      Vec y(full.row(r) + EDGE, full.row(r) + N - EDGE);
      for (auto& v : y) v = v - 0.0;
      rot_full.push_back(lstsq(Au, y, nu, 2)[0]);
      tfy.push_back(2000.0 + double(tf - t2000) / 8766.0);
    }
    Vec rot_s = S.modes(Sm).second;
    const double shift = nanmean_flat(select(Rp, S.m_cal)) - nanmean_flat(select(rot_s, S.m_cal));
    for (auto& v : rot_full) v += shift;
    z.add("m07_tfy", tfy);
    z.add("m07_rot_model", rot_full);
    std::vector<uint8_t> okr = finite(Ro);
    std::set<double> qset;
    Vec q(nt);
    for (size_t i = 0; i < nt; ++i) {
      q[i] = std::floor(ty[i] * 4.0) / 4.0;
      if (okr[i]) qset.insert(q[i]);
    }
    Vec qs(qset.begin(), qset.end()), qm;
    for (double x : qs) {
      std::vector<uint8_t> m(nt);
      for (size_t i = 0; i < nt; ++i) m[i] = okr[i] && q[i] == x;
      qm.push_back(np_mean(select(Ro, m)));
    }
    z.add("m07_quarters", qs);
    z.add("m07_quarter_mean", qm);
  }
  z.save(cfg.path(cfg.out + "/figdata.npz"));
  std::printf("wrote %s\n", cfg.path(cfg.out + "/figdata.npz").c_str());
  return 0;
}

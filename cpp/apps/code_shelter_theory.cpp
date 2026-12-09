// Sheltered first-passage theory against the sheltered ensembles (port of code/run_shelter_theory.py).
// Reads code/out/params.json, ensemble.npz, shelter.json, shelter.npz;
// writes code/out/shelter_theory.json, shelter_theory.npz and shelter_theory_modes.npz (modes of the EG case, fig32).
#include <tbb/parallel_for.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>

#include "coast/code/analytic.hpp"
#include "coast/code/analytic_shelter.hpp"
#include "coast/code/npfun.hpp"
#include "coast/code/shelter_fast.hpp"
#include "coast/json.hpp"
#include "coast/model.hpp"
#include "coast/npy.hpp"
#include "coast/paths.hpp"
#include "coast/stats.hpp"

using namespace coast;
using namespace coast::code;

namespace {
const double NaN = std::numeric_limits<double>::quiet_NaN();
double vmax(const std::vector<double>& v) { return *std::max_element(v.begin(), v.end()); }

struct CaseOut {
  std::vector<double> haz, hazc, nu, mean, sd;
  Nd<double> loc;
  std::function<double(double)> nu_fn;
  double seconds = 0.0;
};
}  // namespace

int main(int argc, char** argv) {
  const std::string od = project_root() + "/code/out";
  // optional: --seed-offset K (shifts the Monte Carlo seeds, to measure the sampling spread) and --outdir DIR
  uint64_t so = 0;
  std::string wd = od;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (std::string(argv[i]) == "--seed-offset") so = std::stoull(argv[i + 1]);
    else if (std::string(argv[i]) == "--outdir") wd = argv[i + 1];
  }
  ensure_dir(wd);
  const Json meta = Json::load(od + "/params.json");
  const Params p = Params::from_json(meta.at("params"));
  const double W_CRIT = meta.at("W_CRIT").num(), W_MAIN = meta.at("W_MAIN").num();
  const int YEAR0 = int(meta.at("YEAR0").integer());
  const Json sh = Json::load(od + "/shelter.json");
  NpzMap sim = load_npz(od + "/shelter.npz");
  NpzMap ens0 = load_npz(od + "/ensemble.npz");
  const std::vector<double> t = ens0.at("t_yr").as<double>(), widths = ens0.at("widths").as<double>();
  const int N = int(p.at("N"));
  const double L = p.at("L"), dy = L / N;
  std::vector<double> tt = {0.0};
  for (size_t i = 0; i < t.size(); i += 30) tt.push_back(t[i]);
  std::vector<std::pair<std::string, std::vector<double>>> B = {{"none", std::vector<double>(tt.size(), 0.0)}};
  for (const char* sk : {"low", "high"}) {
    const auto Bt = ens0.at(std::string("B_") + sk).as<double>();
    std::vector<double> v;
    for (double x : tt) v.push_back(np_interp(x, t, Bt));
    B.push_back({sk, v});
  }
  const std::vector<double> bgrid = linspace(-10.0, 90.0, 201);
  std::vector<double> bar_c;
  for (int i = 0; i < 10; ++i) bar_c.push_back(15.0 + 5.0 * i);
  int iw60 = 0;
  while (widths[iw60] != W_MAIN) ++iw60;
  const std::vector<std::string> CASES = {"base", "E", "EG", "EG1", "EG_smooth", "EG_100", "EG_150", "EG_450", "EG_600"};
  Json res = Json::object();
  Npz z;
  z.add("bgrid", bgrid);
  z.add("bar_c", bar_c);
  z.add("tt", tt);
  z.add("widths", widths);
  npz_add_strings(z, "cases", CASES);
  auto T00 = std::chrono::steady_clock::now();
  auto mk = [&](const std::string& name) {
    const Json& c = sh.at(name);
    return ash::Sheltered(p, c.at("b").num(), int(c.at("mode").integer()), c.at("ell").num(), c.at("eps2").num());
  };

  // ---------------------------------------------------------------- A. single storms: storm map against the PDE
  const std::vector<std::string> ANAMES = {"base", "E", "EG"};
  const double hps[5] = {3.0, 4.0, 5.0, 6.0, 7.0}, taus[3] = {6.0, 12.0, 18.0};
  const double thds[8] = {-15.0, -9.0, -5.0, 0.0, 3.0, 5.0, 9.0, 15.0};
  const double eb = 0.07;
  Nd<double> rows({3 * 5 * 3 * 8, 11});
  for (int ic = 0; ic < 3; ++ic) {
    const Json& c = sh.at(ANAMES[ic]);
    ash::Sheltered T = mk(ANAMES[ic]);
    ash::StormTable tab = T.storm_table(eb);
    const Coefs cf{p.at("Dc"), p.at("kappa"), p.at("a"), c.at("b").num(), p.at("c_ero"), p.at("c_acc")};
    tbb::parallel_for(0, 120, [&](int q) {
      const double hp = hps[q / 24], tau = taus[(q / 8) % 3], thd = thds[q % 8];
      const double th = thd * (PI / 180.0);
      std::vector<double> d(N), u(N), S_th(N, 0.0);
      ash::Sheltered::interp(tab, hp, tau, th, d.data(), u.data());
      for (int i = 0; i < N; ++i)
        for (int k = 0; k < T.nm; ++k) S_th[i] += u[k] * T.V(i, k);
      const double dt = 0.5;
      const int ns = int(8 * tau / dt);
      std::vector<double> E(ns), ph(ns);
      for (int n = 0; n < ns; ++n) {
        const double tm = (n + 0.5) * dt;
        const double Es = hp * hp / 16 * std::exp(-0.5 * std::pow((tm - 4 * tau) / tau, 2));
        E[n] = eb + Es;
        ph[n] = Es * th / E[n];
      }
      const int mode = int(c.at("mode").integer());
      const double ell = c.at("ell").num(), eps2 = c.at("eps2").num(), tb = p.at("tan_beta");
      auto o = solve_single_sh_fast(std::vector<double>(N, 0.0), E, ph, std::vector<double>(ns + 1, 0.0), dt, dy, cf, 0.4, ns,
                               ell, tb, mode, eps2);
      auto r = solve_single_sh_fast(std::vector<double>(N, 0.0), std::vector<double>(ns, eb), std::vector<double>(ns, 0.0),
                               std::vector<double>(ns + 1, 0.0), dt, dy, cf, 0.4, ns, ell, tb, mode, eps2);
      std::vector<double> S(N), d2(N);
      for (int i = 0; i < N; ++i) {
        S[i] = o(0, i) - r(0, i);
        d2[i] = (S[i] - S_th[i]) * (S[i] - S_th[i]);
      }
      const int ip = int(std::min_element(S.begin(), S.end()) - S.begin());
      const int it = int(std::min_element(S_th.begin(), S_th.end()) - S_th.begin());
      double* rw = rows.row(ic * 120 + q);
      const double v[11] = {double(ic), hp, tau, thd, S[ip], S_th[it], (ip + 0.5) * dy, (it + 0.5) * dy,
                            std::sqrt(np_mean(d2)), vmax(S), vmax(S_th)};
      std::copy(v, v + 11, rw);
    });
  }
  npz_add(z, "storm_rows", rows);
  auto dist = [&](double y) { return std::min(y, L - y); };
  for (int ic = 0; ic < 3; ++ic) {
    const std::string& name = ANAMES[ic];
    std::vector<double> rel, ab, rms, acc, rel5, loc50;
    for (int q = 0; q < 120; ++q) {
      const double* r = rows.row(ic * 120 + q);
      rel.push_back(std::abs(r[5] / r[4] - 1));
      ab.push_back(std::abs(r[5] - r[4]));
      rms.push_back(r[8]);
      acc.push_back(std::abs(r[10] - r[9]));
      if (std::abs(r[3]) <= 5.0) rel5.push_back(rel.back());
      if (r[3] != 0.0 || ic > 0) loc50.push_back(std::abs(dist(r[6]) - dist(r[7])) <= 50.0 ? 1.0 : 0.0);
    }
    res["A_" + name + "_min_rel_err_max"] = vmax(rel);
    res["A_" + name + "_min_abs_err_max_m"] = vmax(ab);
    res["A_" + name + "_profile_rms_err_max_m"] = vmax(rms);
    res["A_" + name + "_accretion_abs_err_max_m"] = vmax(acc);
    res["A_" + name + "_min_rel_err_median"] = median(rel);
    res["A_" + name + "_min_rel_err_max_within_5deg"] = vmax(rel5);
    res["A_" + name + "_location_within_50m_share"] = np_mean(loc50);
  }
  std::printf("%s\n", res.dump(1).c_str());
  std::fflush(stdout);

  // ---------------------------------------------------------------- B. ensembles (cases in parallel)
  std::vector<CaseOut> co(CASES.size());
  Nd<double> V_EG;
  std::vector<double> lam_EG;
  tbb::parallel_for(size_t(0), CASES.size(), [&](size_t ic) {
    auto t0 = std::chrono::steady_clock::now();
    ash::Sheltered T = mk(CASES[ic]);
    T.coefs(24, 20000, 3 + so);
    T.moments();
    CaseOut& o = co[ic];
    T.profile(o.mean, o.sd);
    o.haz = T.hazard(bgrid, bar_c, &o.loc, 200000, 4 + so, true, 5);
    o.nu = T.clump_excess(bar_c, 1.5, 200000, 20000, 5 + so).nu;
    o.nu_fn = an::clump_fn(bar_c, o.nu);
    for (size_t k = 0; k < bgrid.size(); ++k) o.hazc.push_back(o.haz[k] / (1.0 + o.nu_fn(bgrid[k])));
    o.seconds = round1(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    if (CASES[ic] == "EG") {
      V_EG = Nd<double>({(size_t)N, (size_t)T.nm}, T.V.v);
      lam_EG = T.lam;
    }
    std::printf("%s theory done in %.1f s\n", CASES[ic].c_str(), o.seconds);
    std::fflush(stdout);
  });
  const std::vector<double> ar = [&] {
    std::vector<double> a;
    for (size_t i = 0; i < bar_c.size(); ++i) a.push_back(double(i));
    return a;
  }();
  for (size_t ic = 0; ic < CASES.size(); ++ic) {
    const std::string& name = CASES[ic];
    const Json& c = sh.at(name);
    CaseOut& o = co[ic];
    z.add("haz_" + name, o.haz);
    z.add("hazc_" + name, o.hazc);
    z.add("nu_" + name, o.nu);
    npz_add(z, "locrate_" + name, o.loc);
    z.add("prof_mean_" + name, o.mean);
    z.add("prof_sd_" + name, o.sd);
    const auto pms = sim.at("prof_mean_" + name).as<double>(), psds = sim.at("prof_sd_" + name).as<double>();
    double dm = 0.0, ds = 0.0;
    for (int i = 0; i < N; ++i) {
      dm = std::max(dm, std::abs(o.mean[i] - pms[i]));
      ds = std::max(ds, std::abs(o.sd[i] - psds[i]));
    }
    Json r = Json::object();
    r["seconds"] = o.seconds;
    r["prof_mean_max_diff_m"] = dm;
    r["prof_sd_max_diff_m"] = ds;
    r["prof_mean_end_theory"] = 0.5 * (o.mean[0] + o.mean[N - 1]);
    r["prof_mean_end_sim"] = c.at("mean_profile_end_m");
    r["prof_mean_min_theory"] = *std::min_element(o.mean.begin(), o.mean.end());
    r["prof_mean_min_sim"] = c.at("mean_profile_min_m");
    r["prof_sd_end_theory"] = 0.5 * (o.sd[0] + o.sd[N - 1]);
    r["prof_sd_end_sim"] = c.at("sd_profile_end_m");
    r["prof_sd_centre_theory"] = o.sd[N / 2];
    r["prof_sd_centre_sim"] = c.at("sd_profile_centre_m");
    r["nu_30"] = o.nu_fn(30.0);
    r["nu_40"] = o.nu_fn(40.0);
    for (int tag = 0; tag < 2; ++tag) {
      const std::string tg = tag == 0 ? "raw" : "clump";
      const std::vector<double>& h = tag == 0 ? o.haz : o.hazc;
      auto hf = [&](double x) { return np_interp(x, bgrid, h); };
      for (auto& [sk, Bk] : B) {
        std::vector<double> med, frac;
        for (size_t iw = 0; iw < widths.size(); ++iw) {
          std::vector<double> bt(tt.size());
          for (size_t q = 0; q < tt.size(); ++q) bt[q] = widths[iw] - W_CRIT - Bk[q];
          const std::vector<double> s = an::survival(tt, bt, hf);
          std::vector<double> oms(s.size());
          for (size_t q = 0; q < s.size(); ++q) oms[q] = 1 - s[q];
          med.push_back(s.back() < 0.5 ? YEAR0 + np_interp(0.5, oms, tt) : NaN);
          frac.push_back(1 - s.back());
          if ((int)iw != iw60) continue;
          z.add("surv_" + tg + "_" + sk + "_" + name, s);
          r["frac_2100_" + sk + "_" + tg] = 1 - s.back();
          for (double q : {0.25, 0.5, 0.75})
            r["q" + std::to_string(int(q * 100)) + "_" + sk + "_" + tg] =
                s.back() < 1 - q ? Json(YEAR0 + np_interp(q, oms, tt)) : Json();
          if (tag == 1) {
            // where the first loss happens: mixture of the crossing-location distributions along b(t)
            const size_t nl = bar_c.size();
            Nd<double> pi({nl, (size_t)N});
            for (size_t j = 0; j < nl; ++j) {
              const double sum = std::max(np_sum(o.loc.row(j), N), 1e-300);
              for (int k = 0; k < N; ++k) pi(j, k) = o.loc(j, k) / sum;
            }
            std::vector<double> pl(N, 0.0);
            for (size_t q = 0; q + 1 < s.size(); ++q) {
              const double wt = -(s[q + 1] - s[q]);
              const double bm = 0.5 * (bt[q + 1] + bt[q]);
              const double idx = std::min(std::max(np_interp(bm, bar_c, ar), 0.0), double(nl - 1));
              const int i0 = int(std::floor(idx)), i1 = std::min(i0 + 1, int(nl) - 1);
              const double f = idx - i0;
              for (int k = 0; k < N; ++k) pl[k] += wt * ((1 - f) * pi(i0, k) + f * pi(i1, k));
            }
            z.add("locdist_" + sk + "_" + name, pl);
            const double psum = np_sum(pl);
            if (psum > 0) {
              std::vector<double> pn(N), dd(N);
              std::vector<int> order(N);
              for (int k = 0; k < N; ++k) {
                pn[k] = pl[k] / psum;
                dd[k] = std::min(k, N - 1 - k) * dy + dy / 2;
                order[k] = k;
              }
              std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return dd[a] < dd[b]; });
              double cdf = 0.0, dmed = dd[order[N - 1]];
              for (int k = 0; k < N; ++k) {
                cdf += pn[order[k]];
                if (cdf >= 0.5) { dmed = dd[order[k]]; break; }
              }
              double w100 = 0.0, half = 0.0;
              std::vector<double> a100, ahalf;
              for (int k = 0; k < N; ++k)
                if (dd[k] <= 100) a100.push_back(pn[k]);
              for (int k = 0; k < N / 2; ++k) ahalf.push_back(pn[k]);
              w100 = np_sum(a100);
              half = np_sum(ahalf);
              r["loc_dist_median_m_" + sk + "_theory"] = dmed;
              r["loc_within_100m_" + sk + "_theory"] = w100;
              r["loc_y_lt_half_" + sk + "_theory"] = half;
            }
          }
        }
        z.add("median_" + tg + "_" + sk + "_" + name, med);
        z.add("frac_" + tg + "_" + sk + "_" + name, frac);
      }
    }
    for (auto& [sk, Bk] : B) {
      auto idx = sim.at("fp60_" + sk + "_" + name).as<int64_t>();
      std::sort(idx.begin(), idx.end());
      r["frac_2100_" + sk + "_sim"] = c.at("frac_2100_" + sk);
      for (double q : {0.25, 0.5, 0.75}) {
        const int64_t v = idx[size_t(q * idx.size())];
        r["q" + std::to_string(int(q * 100)) + "_" + sk + "_sim"] = v < (int64_t)t.size() ? Json(YEAR0 + t[v]) : Json();
      }
      for (const char* k : {"loc_dist_median_m_", "loc_within_100m_", "loc_y_lt_half_"})
        r[k + sk + "_sim"] = c.has(k + sk) ? c.at(k + sk) : Json();
    }
    res[name] = r;
    std::printf("%s %s\n", name.c_str(), r.dump(0).c_str());
  }
  z.save(wd + "/shelter_theory.npz");
  res.save(wd + "/shelter_theory.json");
  Npz zm;  // generalised modes of the EG case for fig32
  npz_add(zm, "V_EG", V_EG);
  zm.add("lam_EG", lam_EG);
  zm.save(wd + "/shelter_theory_modes.npz");
  std::printf("total %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - T00).count());
  return 0;
}

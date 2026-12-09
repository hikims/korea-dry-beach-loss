// First ensemble simulation: pocket beach, 2025-2100, two temperature scenarios (port of code/run_ensemble.py).
// Writes code/out/ensemble.npz (derived diagnostics) and code/out/params.json.
#include <chrono>
#include <cmath>
#include <cstdio>

#include "coast/code/npfun.hpp"
#include "coast/json.hpp"
#include "coast/model.hpp"
#include "coast/paths.hpp"
#include "coast/stats.hpp"

using namespace coast;
using namespace coast::code;

namespace {
const int M = 1000, NYEARS = 75, SPIN = 5, YEAR0 = 2025;
const double W_CRIT = 5.0, W_MAIN = 60.0, STORM_GAMMA = 0.03;

// first day index at which series - B <= -(width - W_CRIT); -1 if never. series: (M, ndays)
Nd<int32_t> first_passage(const Nd<float>& ser, const std::vector<double>& Bk, const std::vector<double>& widths) {
  const size_t Mm = ser.dim(0), nd = ser.dim(1);
  Nd<int32_t> fp({widths.size(), Mm}, -1);
  for (size_t iw = 0; iw < widths.size(); ++iw) {
    const double thr = -(widths[iw] - W_CRIT);
    for (size_t m = 0; m < Mm; ++m) {
      const float* s = ser.row(m);
      for (size_t d = 0; d < nd; ++d)
        if (double(s[d]) - Bk[d] <= thr) {
          fp(iw, m) = int32_t(d);
          break;
        }
    }
  }
  return fp;
}
}  // namespace

int main() {
  const std::string out_dir = project_root() + "/code/out";
  ensure_dir(out_dir);
  Params p = Params::defaults();
  const WaveVec w = wave_vector(p);
  const int N = int(p.at("N"));
  const double L = p.at("L"), dtf = p.at("dtf");
  auto ens = [&](int N_, double b, const std::vector<double>& int_fac, int M_, int ny, int seed) {
    Coefs c{p.at("Dc"), p.at("kappa"), p.at("a"), b, p.at("c_ero"), p.at("c_acc")};
    std::vector<double> itf(int_fac.begin(), int_fac.begin() + ny);
    return run_ensemble(M_, ny, SPIN, seed, N_, L, c, dtf, w, std::vector<double>(ny, 1.0), itf, 0.4);
  };
  const std::vector<double> ones(NYEARS, 1.0);
  auto t0 = std::chrono::steady_clock::now();

  // 1. centre the stationary mean shoreline at S = 0 by shifting b
  const double S0 = mean32(ens(N, p.at("b"), ones, 256, 30, 900).mean.v);
  const double b = p.at("b") + p.at("a") * S0;
  p["b_centred"] = b;
  const double b_ode = p.at("b") + p.at("a") * double(mean32(ens(1, p.at("b"), ones, 256, 30, 900).mean.v));
  p["b_centred_ode"] = b_ode;

  // 2. temperature scenarios -> Bruun offset B(t), daily
  const int steps_y = int(HOURS_PER_YEAR / dtf);
  const int ndays = NYEARS * steps_y / STEPS_PER_DAY;
  std::vector<double> t_yr(ndays);
  for (int i = 0; i < ndays; ++i) t_yr[i] = double(i + 1) / 365.25;
  struct Scen { const char* name; double Ta, Tb; };
  const Scen scen[2] = {{"low", 1.3, 1.8}, {"high", 1.3, 4.4}};
  std::vector<double> B[2], eta[2], Tp[2];
  for (int k = 0; k < 2; ++k) {
    std::vector<double> yrs(ndays + 1, 0.0);
    std::copy(t_yr.begin(), t_yr.end(), yrs.begin() + 1);
    auto T = temperature_path(yrs, scen[k].Ta, scen[k].Tb);
    Tp[k].assign(T.begin() + 1, T.end());
    auto be = bruun_offset(t_yr, Tp[k], p.at("alpha_slr"), p.at("T_ref"), p.at("tan_beta"));
    B[k] = be.first;
    eta[k] = be.second;
  }
  const std::vector<double> Bnone(ndays, 0.0);

  // 3. ensembles in the Bruun frame
  EnsembleOut e = ens(N, b, ones, M, NYEARS, 5000);                    // PDE, stationary storms
  Nd<float> mean_ode = ens(1, b_ode, ones, M, NYEARS, 5000).mean;     // ODE (N = 1), same forcing
  std::vector<double> yh(NYEARS);
  for (int i = 0; i < NYEARS; ++i) yh[i] = double(i) + 0.5;
  auto T_year = temperature_path(yh, scen[1].Ta, scen[1].Tb);
  std::vector<double> int_fac(NYEARS);
  for (int i = 0; i < NYEARS; ++i) int_fac[i] = 1.0 + STORM_GAMMA * (T_year[i] - scen[1].Ta);
  EnsembleOut es = ens(N, b, int_fac, M, NYEARS, 5000);                // PDE, intensifying storms
  std::printf("simulations done in %.1f s\n",
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

  std::vector<double> widths;
  for (int i = 0; i < 15; ++i) widths.push_back(30.0 + i * 5.0);
  Npz z;
  z.add("t_yr", t_yr);
  z.add("widths", widths);
  z.add("field0", e.field0.v.data(), {3650, (size_t)N});
  std::vector<double> y(N);
  for (int i = 0; i < N; ++i) y[i] = (i + 0.5) * L / N;
  z.add("y", y);
  struct Case { const char* name; const Nd<float>* ser; const std::vector<double>* Bk; };
  const Case cases[7] = {{"pde_none", &e.smin, &Bnone},       {"pde_low", &e.smin, &B[0]},
                         {"pde_high", &e.smin, &B[1]},        {"ode_low", &mean_ode, &B[0]},
                         {"ode_high", &mean_ode, &B[1]},      {"pdemean_high", &e.mean, &B[1]},
                         {"pde_high_storm", &es.smin, &B[1]}};
  std::vector<Nd<int32_t>> fps;
  for (auto& c : cases) {
    fps.push_back(first_passage(*c.ser, *c.Bk, widths));
    npz_add(z, std::string("fp_") + c.name, fps.back());
  }
  // location of the first passage (cell index) for the PDE cases
  struct LocCase { const char* name; int ifp; const Nd<int16_t>* im; };
  const LocCase lcases[3] = {{"pde_low", 1, &e.imin}, {"pde_high", 2, &e.imin}, {"pde_high_storm", 6, &es.imin}};
  std::vector<Nd<int16_t>> locs;
  for (auto& c : lcases) {
    const Nd<int32_t>& fp = fps[c.ifp];
    Nd<int16_t> loc({widths.size(), (size_t)M}, -1);
    for (size_t iw = 0; iw < widths.size(); ++iw)
      for (int m = 0; m < M; ++m)
        if (fp(iw, m) >= 0) loc(iw, m) = (*c.im)(m, fp(iw, m));
    locs.push_back(loc);
    npz_add(z, std::string("loc_") + c.name, loc);
  }
  const double qs[5] = {5, 25, 50, 75, 95};
  const int nq = (ndays + 4) / 5;
  for (int k = 0; k < 2; ++k) {
    const std::string sk = scen[k].name;
    z.add("B_" + sk, B[k]);
    z.add("eta_" + sk, eta[k]);
    z.add("T_" + sk, Tp[k]);
    for (int which = 0; which < 2; ++which) {
      const Nd<float>& a = which == 0 ? e.mean : e.smin;
      Nd<double> q({5, (size_t)nq});
      std::vector<double> col(M);
      for (int jd = 0; jd < nq; ++jd) {
        const int d = 5 * jd;
        for (int m = 0; m < M; ++m) col[m] = double(a(m, d)) - B[k][d];
        std::sort(col.begin(), col.end());
        for (int iq = 0; iq < 5; ++iq) q(iq, jd) = quantile_sorted(col, qs[iq] / 100.0);
      }
      npz_add(z, (which == 0 ? "q_mean_" : "q_min_") + sk, q);
    }
  }
  std::vector<double> t_q;
  for (int d = 0; d < ndays; d += 5) t_q.push_back(t_yr[d]);
  z.add("t_q", t_q);
  // seasonal composite of the rotation mode and of the mean (Bruun frame)
  std::vector<int> month(ndays);
  for (int d = 0; d < ndays; ++d) {
    const int doy = int(std::fmod(double(d), 365.25));
    month[d] = std::min(doy / 31, 11);
  }
  std::vector<float> a1m(12), a1s(12), mmm(12);
  for (int k = 0; k < 12; ++k) {
    std::vector<float> va, vm;
    // amp1[:, month == k] is F-ordered in numpy, so the reduction runs over the members first
    for (int d = 0; d < ndays; ++d)
      if (month[d] == k)
        for (int m = 0; m < M; ++m) {
          va.push_back(e.amp1(m, d));
          vm.push_back(e.mean(m, d));
        }
    a1m[k] = mean32(va);
    a1s[k] = std32(va);
    mmm[k] = mean32(vm);
  }
  z.add("amp1_month_mean", a1m);
  z.add("amp1_month_sd", a1s);
  z.add("mean_month_mean", mmm);
  auto sample = [&](const Nd<float>& a) {
    Nd<float> s({5, 3650});
    for (int m = 0; m < 5; ++m)
      for (int d = 0; d < 3650; ++d) s(m, d) = a(m, d);
    return s;
  };
  npz_add(z, "sample_mean", sample(e.mean));
  npz_add(z, "sample_amp1", sample(e.amp1));
  npz_add(z, "sample_min", sample(e.smin));
  // forcing of member 0 (same seed and season phase as in run_ensemble)
  const int nsteps = (SPIN + NYEARS) * steps_y;
  Forcing f = make_forcing(nsteps, dtf, 5000, w, nullptr, nullptr, -SPIN * steps_y * dtf);
  std::vector<double> hs0(3 * steps_y), phi0(3 * steps_y);
  for (int i = 0; i < 3 * steps_y; ++i) {
    hs0[i] = 4.0 * std::sqrt(f.E[SPIN * steps_y + i]);
    phi0[i] = f.phi[SPIN * steps_y + i];
  }
  z.add("hs0", hs0);
  z.add("phi0", phi0);
  z.save(out_dir + "/ensemble.npz");

  // summary statistics
  Json summ = Json::object();
  summ["M"] = M;
  summ["S0_shift"] = S0;
  summ["b_centred"] = b;
  summ["mean_of_mean"] = double(mean32(e.mean.v));
  summ["sd_mean"] = double(std32(e.mean.v));
  summ["sd_mean_ode"] = double(std32(mean_ode.v));
  summ["sd_amp1"] = double(std32(e.amp1.v));
  {
    std::vector<float> am;
    for (int m = 0; m < M; ++m)
      for (int yy = 0; yy < NYEARS; ++yy) {
        float mn = e.smin(m, yy * 365);
        for (int d = 1; d < 365; ++d) mn = std::min(mn, e.smin(m, yy * 365 + d));
        am.push_back(mn);
      }
    summ["annual_min_median"] = double(median32(am));
  }
  summ["eta_2100_low"] = eta[0].back();
  summ["eta_2100_high"] = eta[1].back();
  summ["B_2100_low"] = B[0].back();
  summ["B_2100_high"] = B[1].back();
  int iw = 0;
  while (widths[iw] != W_MAIN) ++iw;
  for (size_t ic = 0; ic < 7; ++ic) {
    const std::string name = cases[ic].name;
    std::vector<int> fs(M);
    int nhit = 0;
    for (int m = 0; m < M; ++m) {
      const int v = fps[ic](iw, m);
      nhit += v >= 0;
      fs[m] = v >= 0 ? v : ndays + 1;
    }
    const double frac = double(nhit) / M;
    std::sort(fs.begin(), fs.end());
    summ["frac_hit_by_2100_" + name] = frac;
    summ["median_year_" + name] = frac > 0.5 ? Json(double(YEAR0) + t_yr[fs[M / 2]]) : Json();
  }
  for (size_t ic = 0; ic < 3; ++ic) {
    const std::string name = lcases[ic].name;
    int n = 0, nend = 0, nhalf = 0;
    for (int m = 0; m < M; ++m) {
      const int l = locs[ic](iw, m);
      if (l < 0) continue;
      ++n;
      nend += (l == 0 || l == 1 || l == N - 2 || l == N - 1);
      nhalf += l < N / 2;
    }
    summ["frac_first_hit_in_end_cells_" + name] = n ? Json(double(nend) / n) : Json();
    summ["frac_first_hit_y_lt_half_" + name] = n ? Json(double(nhalf) / n) : Json();
  }
  Json meta = Json::object();
  meta["params"] = p.to_json();
  meta["summary"] = summ;
  meta["W_MAIN"] = W_MAIN;
  meta["W_CRIT"] = W_CRIT;
  meta["STORM_GAMMA"] = STORM_GAMMA;
  meta["YEAR0"] = YEAR0;
  Json sc = Json::object();
  for (auto& s : scen) sc[s.name] = std::vector<double>{s.Ta, s.Tb};
  meta["scenarios"] = sc;
  meta.save(out_dir + "/params.json");
  for (auto& kv : summ.items()) std::printf("%-45s %s\n", kv.first.c_str(), kv.second.dump(0).c_str());
  std::printf("total %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  return 0;
}

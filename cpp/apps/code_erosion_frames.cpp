// Shoreline runs behind the plan-view images of code/make_erosion_images.py.
// Reads code/out/params.json and code/out/ensemble.npz; writes
//   code/out/erosion_frames.npz   storm      (3, ns, N)  one oblique storm on a straight beach, hourly, kappa x 0.25, 1, 4
//                                 kfac, storm_dt, storm_t_pre, storm_t_peak, storm_t_end
//                                 century_years (NY, N)   member of fig21, the narrowest moment of every year (kappa x 1)
//                                 century_ymin_idx (NY)   its step index (3-hourly, from 2025)
//                                 century_loss (3, N)     the three diffusion strengths at the day of first loss (kappa x 1)
//                                 century_i_loss, century_first (3), member
//   code/out/erosion_images.json  summary numbers (as before)
#include <tbb/parallel_for.h>

#include <chrono>
#include <cmath>
#include <cstdio>

#include "coast/code/npfun.hpp"
#include "coast/json.hpp"
#include "coast/model.hpp"
#include "coast/npy.hpp"
#include "coast/paths.hpp"
#include "coast/stats.hpp"

using namespace coast;
using namespace coast::code;

namespace {
std::string kname(double f) { return f == 0.25 ? "k0.25" : f == 1.0 ? "k1" : "k4"; }
}  // namespace

int main() {
  const std::string od = project_root() + "/code/out";
  const Json meta = Json::load(od + "/params.json");
  const Params p = Params::from_json(meta.at("params"));
  const int Y0 = int(meta.at("YEAR0").integer());
  const double W0 = meta.at("W_MAIN").num(), W_CRIT = meta.at("W_CRIT").num();
  const double b = p.at("b_centred"), L = p.at("L"), dtf = p.at("dtf");
  const int N = int(p.at("N"));
  const double dy = L / N;
  const std::vector<double> KFAC = {0.25, 1.0, 4.0};
  auto coefs = [&](double f) { return Coefs{p.at("Dc"), p.at("kappa") * f, p.at("a"), b, p.at("c_ero"), p.at("c_acc")}; };
  auto T0 = std::chrono::steady_clock::now();
  Npz z;
  Json info = Json::object();

  // ---------------------------------------------------------------- 1. one oblique storm on a straight beach
  const double HP = 6.0, TAU = 12.0, THD = 5.0, EB = 0.05, DT = 1.0, T_PRE = 48.0, T_AFTER = 366.0 * 24.0;
  const double t_peak = T_PRE + 4.0 * TAU;
  const int ns = int((t_peak + 4.0 * TAU + T_AFTER) / DT);
  std::vector<double> E(ns), phi(ns);
  for (int n = 0; n < ns; ++n) {
    const double tt = (n + 0.5) * DT;
    const double Es = HP * HP / 16.0 * std::exp(-0.5 * std::pow((tt - t_peak) / TAU, 2));
    E[n] = EB + Es;
    phi[n] = Es * (THD * (PI / 180.0)) / E[n];
  }
  std::vector<Nd<double>> storm(3);
  tbb::parallel_for(0, 3, [&](int k) {
    storm[k] = solve_single(std::vector<double>(N, 0.0), E, phi, std::vector<double>(ns + 1, 0.0), DT, dy, coefs(KFAC[k]),
                            0.4, 1);
  });
  Nd<double> st({3, (size_t)ns, (size_t)N});
  for (int k = 0; k < 3; ++k) std::copy(storm[k].v.begin(), storm[k].v.end(), st.row(k));
  npz_add(z, "storm", st);
  z.add("kfac", KFAC);
  z.scalar("storm_dt", DT);
  z.scalar("storm_t_pre", T_PRE);
  z.scalar("storm_t_peak", t_peak);
  const double t_end = t_peak + 3.0 * TAU;
  z.scalar("storm_t_end", t_end);
  auto at = [&](double hours) { return std::min(int(std::nearbyint(hours / DT)) - 1, ns - 1); };
  Json js = Json::object();
  js["Hp"] = HP;
  js["tau_h"] = TAU;
  js["direction_deg"] = THD;
  for (int k = 0; k < 3; ++k) {
    const double* s_end = storm[k].row(at(t_end));
    const double* s60 = storm[k].row(at(t_end + 1440.0));
    const double mn = np_mean(s_end, N);
    int ner = 0;
    for (int i = 0; i < N; ++i) ner += s_end[i] < mn - 5.0;
    Json e = Json::object();
    e["end_min_m"] = *std::min_element(s_end, s_end + N);
    e["mean_m"] = mn;
    e["eroded_length_gt5m_m"] = double(ner) * dy;
    e["end_min_60d_m"] = *std::min_element(s60, s60 + N);
    e["tilt_60d_m"] = ptp(s60, N);
    js[kname(KFAC[k])] = e;
  }
  info["storm"] = js;

  // ---------------------------------------------------------------- 2. one ensemble member, high scenario
  NpzMap ens = load_npz(od + "/ensemble.npz");
  const auto t_yr = ens.at("t_yr").as<double>(), widths = ens.at("widths").as<double>();
  const auto B_high = ens.at("B_high").as<double>();
  int iw = 0;
  while (widths[iw] != W0) ++iw;
  const size_t Mm = ens.at("fp_pde_high").dim(1);
  const auto fpall = ens.at("fp_pde_high").as<int64_t>();
  std::vector<int64_t> fp(fpall.begin() + iw * Mm, fpall.begin() + (iw + 1) * Mm), hits;
  for (auto v : fp)
    if (v >= 0) hits.push_back(v);
  std::sort(hits.begin(), hits.end());
  const int64_t med_day = hits[fp.size() / 2];
  int member = 0;
  int64_t best = -1;
  for (size_t m = 0; m < fp.size(); ++m) {
    const int64_t d = fp[m] >= 0 ? std::abs(fp[m] - med_day) : 1000000000;
    if (best < 0 || d < best) { best = d; member = int(m); }
  }
  const int steps_y = int(HOURS_PER_YEAR / dtf), SPIN = 5, NY = 75;
  const int nspin = SPIN * steps_y, nsteps = (SPIN + NY) * steps_y;
  const WaveVec w = wave_vector(p);
  Forcing f = make_forcing(nsteps, dtf, uint32_t(5000 + member), w, nullptr, nullptr, -nspin * dtf);
  std::vector<double> tx = {0.0}, Bx = {0.0};
  tx.insert(tx.end(), t_yr.begin(), t_yr.end());
  Bx.insert(Bx.end(), B_high.begin(), B_high.end());
  std::vector<double> Barr(nsteps + 1);
  for (int n = 0; n <= nsteps; ++n) Barr[n] = np_interp(double(n - nspin) * dtf / HOURS_PER_YEAR, tx, Bx);
  std::vector<Nd<double>> cent(3);
  tbb::parallel_for(0, 3, [&](int k) { cent[k] = solve_single(std::vector<double>(N, 0.0), f.E, f.phi, Barr, dtf, dy, coefs(KFAC[k]), 0.4, 1); });
  const int nrec = nsteps - nspin;
  auto row = [&](int k, int i) { return cent[k].row(nspin + i); };
  auto rmin = [&](int k, int i) { return *std::min_element(row(k, i), row(k, i) + N); };
  auto yr_of = [&](int i) { return Y0 + double(i + 1) * dtf / HOURS_PER_YEAR; };
  std::vector<int64_t> first(3, -1);
  for (int k = 0; k < 3; ++k)
    for (int i = 0; i < nrec; ++i)
      if (rmin(k, i) <= -(W0 - W_CRIT)) { first[k] = i; break; }
  const int i_loss = int(first[1]);
  std::vector<int64_t> ymin_idx(NY);
  Nd<double> years({(size_t)NY, (size_t)N});
  for (int y = 0; y < NY; ++y) {
    int ib = y * steps_y;
    for (int i = y * steps_y + 1; i < (y + 1) * steps_y; ++i)
      if (rmin(1, i) < rmin(1, ib)) ib = i;
    ymin_idx[y] = ib;
    std::copy(row(1, ib), row(1, ib) + N, years.row(y));
  }
  Nd<double> loss({3, (size_t)N});
  for (int k = 0; k < 3; ++k) std::copy(row(k, i_loss), row(k, i_loss) + N, loss.row(k));
  npz_add(z, "century_years", years);
  z.add("century_ymin_idx", ymin_idx);
  npz_add(z, "century_loss", loss);
  z.scalar("century_i_loss", int64_t(i_loss));
  z.add("century_first", first);
  z.scalar("member", int64_t(member));
  z.save(od + "/erosion_frames.npz");
  Json jc = Json::object(), fl = Json::object(), em = Json::object(), mm = Json::object();
  jc["member"] = member;
  jc["seed"] = 5000 + member;
  for (int k = 0; k < 3; ++k) {
    fl[kname(KFAC[k])] = first[k] >= 0 ? Json(yr_of(int(first[k]))) : Json();
    em[kname(KFAC[k])] = rmin(k, i_loss);
    mm[kname(KFAC[k])] = np_mean(row(k, i_loss), N);
  }
  jc["first_loss_year"] = fl;
  jc["end_min_at_k1_loss_m"] = em;
  jc["mean_at_k1_loss_m"] = mm;
  jc["bruun_at_k1_loss_m"] = np_interp(yr_of(i_loss) - Y0, t_yr, B_high);
  info["century"] = jc;
  info.save(od + "/erosion_images.json");
  std::printf("%s\ndone in %.1f s\n", info.dump(1).c_str(),
              std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count());
  return 0;
}

// Computations behind code/make_figures_shelter.py (fig24 heat map, fig30/31 plan views, anim_storm_shelter.gif).
// Reads code/out/params.json, shelter.json, ensemble.npz, erosion_images.json; writes
//   code/out/shelter_figdata.npz   fig24_yy, fig24_ang, fig24_Z    energy factor K_d^2 (ell 300 m, Hs 5 m)
//                                  storm (3, ns, N)                 storm of fig18 for base, E, EG (hourly)
//                                  storm_dt, storm_t_pre, storm_t_peak, storm_t_end
//                                  cent_loss (3, N), i_loss         member of fig21 at the first loss of the base case
//   code/out/shelter_figdata.json  "storm" and "century" summaries of figures_shelter_summary.json
#include <tbb/parallel_for.h>

#include <chrono>
#include <cmath>
#include <cstdio>

#include "coast/code/npfun.hpp"
#include "coast/code/shelter_fast.hpp"
#include "coast/json.hpp"
#include "coast/model.hpp"
#include "coast/npy.hpp"
#include "coast/paths.hpp"
#include "coast/stats.hpp"

using namespace coast;
using namespace coast::code;

int main() {
  const std::string od = project_root() + "/code/out";
  const Json meta = Json::load(od + "/params.json");
  const Params p = Params::from_json(meta.at("params"));
  const int Y0 = int(meta.at("YEAR0").integer());
  const double W0 = meta.at("W_MAIN").num(), W_CRIT = meta.at("W_CRIT").num();
  const Json res = Json::load(od + "/shelter.json");
  const double L = p.at("L"), dtf = p.at("dtf"), tb = p.at("tan_beta"), b_pv = p.at("b_centred");
  const int N = int(p.at("N"));
  const double dy = L / N;
  std::vector<double> yc(N);
  for (int i = 0; i < N; ++i) yc[i] = (i + 0.5) * dy;
  auto T0 = std::chrono::steady_clock::now();
  Npz z;
  Json summ = Json::object();

  // Fig 24: energy factor K_d^2 along the beach against the breaker angle, storm waves
  {
    const double ELL = 300.0;
    std::vector<double> psi0, psiL;
    ray_angles(N * 4, L, ELL, psi0, psiL);
    std::vector<double> yy(N * 4);
    for (int i = 0; i < N * 4; ++i) yy[i] = (i + 0.5) * L / (N * 4);
    const std::vector<double> ang = linspace(-12.0, 12.0, 97);
    Nd<double> Z({ang.size(), yy.size()});
    std::vector<double> Kd(yy.size(), 1.0);
    for (size_t i = 0; i < ang.size(); ++i) {
      kd_profile(Kd.data(), N * 4, 25.0 / 16.0, ang[i] * (PI / 180.0), psi0.data(), psiL.data(), ELL, tb, 1);
      for (size_t j = 0; j < yy.size(); ++j) Z(i, j) = Kd[j] * Kd[j];
    }
    z.add("fig24_yy", yy);
    z.add("fig24_ang", ang);
    npz_add(z, "fig24_Z", Z);
  }

  // plan views
  const std::vector<std::string> PCASE = {"base", "E", "EG"};
  auto cf = [&](double b) { return Coefs{p.at("Dc"), p.at("kappa"), p.at("a"), b, p.at("c_ero"), p.at("c_acc")}; };
  auto mode = [&](const std::string& k) { return int(res.at(k).at("mode").integer()); };
  auto ell = [&](const std::string& k) { return res.at(k).at("ell").num(); };
  auto eps2 = [&](const std::string& k) { return res.at(k).at("eps2").num(); };
  // one oblique storm on a straight beach, the storm of fig18, same b for the three cases
  const double HP = 6.0, TAU = 12.0, THD = 5.0, EB = 0.05, DT = 1.0, T_PRE = 48.0;
  const double t_peak = T_PRE + 4.0 * TAU;
  const int ns = int((t_peak + 4.0 * TAU + 366.0 * 24.0) / DT);
  std::vector<double> E(ns), phi(ns);
  for (int n = 0; n < ns; ++n) {
    const double tt = (n + 0.5) * DT;
    const double Es = HP * HP / 16.0 * std::exp(-0.5 * std::pow((tt - t_peak) / TAU, 2));
    E[n] = EB + Es;
    phi[n] = Es * (THD * (PI / 180.0)) / E[n];
  }
  std::vector<Nd<double>> storm(3);
  tbb::parallel_for(0, 3, [&](int k) {
    const std::string& c = PCASE[k];
    storm[k] = solve_single_sh_fast(std::vector<double>(N, 0.0), E, phi, std::vector<double>(ns + 1, 0.0), DT, dy, cf(b_pv), 0.4,
                               1, ell(c), tb, mode(c), eps2(c));
  });
  Nd<double> st({3, (size_t)ns, (size_t)N});
  for (int k = 0; k < 3; ++k) std::copy(storm[k].v.begin(), storm[k].v.end(), st.row(k));
  npz_add(z, "storm", st);
  const double t_end = t_peak + 3.0 * TAU;
  z.scalar("storm_dt", DT);
  z.scalar("storm_t_pre", T_PRE);
  z.scalar("storm_t_peak", t_peak);
  z.scalar("storm_t_end", t_end);
  auto at = [&](double hours) { return std::min(int(std::nearbyint(hours / DT)) - 1, ns - 1); };
  Json js = Json::object();
  for (int k = 0; k < 3; ++k) {
    const double* s = storm[k].row(at(t_end));
    const int im = int(std::min_element(s, s + N) - s);
    Json e = Json::object();
    e["end_min_m"] = s[im];
    e["end_min_at_m"] = yc[im];
    e["wall_cell_m"] = s[0];
    e["mean_m"] = np_mean(s, N);
    e["max_m"] = *std::max_element(s, s + N);
    js[PCASE[k]] = e;
  }
  summ["storm"] = js;

  // the ensemble member of fig21 under the high scenario, each case with its own centred b
  const Json info = Json::load(od + "/erosion_images.json");
  const int member = int(info.at("century").at("member").integer());
  NpzMap ens = load_npz(od + "/ensemble.npz");
  const auto t = ens.at("t_yr").as<double>(), B_high = ens.at("B_high").as<double>();
  const int steps_y = int(HOURS_PER_YEAR / dtf), SPIN = 5, NY = 75;
  const int nspin = SPIN * steps_y, nsteps = (SPIN + NY) * steps_y, nrec = nsteps - nspin;
  Forcing f = make_forcing(nsteps, dtf, uint32_t(5000 + member), wave_vector(p), nullptr, nullptr, -nspin * dtf);
  std::vector<double> tx = {0.0}, Bx = {0.0};
  tx.insert(tx.end(), t.begin(), t.end());
  Bx.insert(Bx.end(), B_high.begin(), B_high.end());
  std::vector<double> Barr(nsteps + 1);
  for (int n = 0; n <= nsteps; ++n) Barr[n] = np_interp(double(n - nspin) * dtf / HOURS_PER_YEAR, tx, Bx);
  std::vector<Nd<double>> cent(3);
  tbb::parallel_for(0, 3, [&](int k) {
    const std::string& c = PCASE[k];
    cent[k] = solve_single_sh_fast(std::vector<double>(N, 0.0), f.E, f.phi, Barr, dtf, dy, cf(res.at(c).at("b").num()), 0.4, 1,
                              ell(c), tb, mode(c), eps2(c));
  });
  auto row = [&](int k, int i) { return cent[k].row(nspin + i); };
  auto yr_of = [&](int i) { return Y0 + double(i + 1) * dtf / HOURS_PER_YEAR; };
  std::vector<int> first(3, -1);
  for (int k = 0; k < 3; ++k)
    for (int i = 0; i < nrec; ++i)
      if (*std::min_element(row(k, i), row(k, i) + N) <= -(W0 - W_CRIT)) { first[k] = i; break; }
  const int i_loss = first[0];
  Nd<double> loss({3, (size_t)N});
  Json jc = Json::object(), fl = Json::object(), mn = Json::object(), ml = Json::object();
  jc["member"] = member;
  for (int k = 0; k < 3; ++k) {
    const double* s = row(k, i_loss);
    std::copy(s, s + N, loss.row(k));
    const int im = int(std::min_element(s, s + N) - s);
    fl[PCASE[k]] = first[k] >= 0 ? Json(yr_of(first[k])) : Json();
    mn[PCASE[k]] = s[im];
    ml[PCASE[k]] = yc[im];
  }
  jc["first_loss_year"] = fl;
  jc["min_at_base_loss_m"] = mn;
  jc["min_location_m"] = ml;
  summ["century"] = jc;
  npz_add(z, "cent_loss", loss);
  z.scalar("i_loss", int64_t(i_loss));
  z.save(od + "/shelter_figdata.npz");
  summ.save(od + "/shelter_figdata.json");
  std::printf("%s\ndone in %.1f s\n", summ.dump(1).c_str(),
              std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count());
  return 0;
}

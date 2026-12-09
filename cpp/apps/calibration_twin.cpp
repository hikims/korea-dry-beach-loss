// Twin experiment (port of calibration/twin.py): can this calibration recover known parameters from data with the
// sampling and noise of the satellite series? Synthetic observations = model with known parameters + trend +
// set-up term + noise, at the actual scene times and with the actual gaps; then the same fit and blind test as for
// the real data. Noise = scene-wide shift + scene-wide rotation + independent error per transect; the normal
// variates are numpy's default_rng(seed).standard_normal stream (bit for bit).
//   calibration_twin [--site NAME]       writes <out>/twin.json; the 16 runs are parallel TBB tasks.
#include <tbb/parallel_for.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include "coast/calibration/common.hpp"
#include "coast/calibration/site.hpp"
#include "coast/stats.hpp"

using namespace coast;
using namespace coast::cal;

struct Task {
  std::string name;
  double fac;
  int seed;
};

int main(int argc, char** argv) {
  SiteCfg cfg = site_from_args(argc, argv);
  const double t0 = wall_seconds();
  const Site S0(cfg);
  const size_t nt = S0.nt();
  const int N = S0.N;
  std::vector<double> SC(N);
  const double smean = np_mean(S0.s);
  for (int j = 0; j < N; ++j) SC[j] = (S0.s[j] - smean) / S0.L;
  const double G_SETUP = cfg.twin_setup;
  const double TREND = std::find(S0.use.begin(), S0.use.end(), "trend") != S0.use.end() ? -0.2 : 0.0;
  const std::vector<std::pair<std::string, std::vector<double>>> TRUTH{
      {"idealised", {-0.009, -0.2, -0.13, 5000.0}}, {"weak", cfg.twin_weak}};
  auto truth = [&](const std::string& n) {
    for (auto& [k, v] : TRUTH)
      if (k == n) return v;
    throw std::runtime_error("truth");
  };
  std::vector<Task> tasks;
  for (auto& [n, v] : TRUTH)
    for (double fac : {1.0, 0.5})
      for (int k = 0; k < 4; ++k) tasks.push_back({n, fac, 10 + k});

  std::vector<Json> R(tasks.size());
  tbb::parallel_for(size_t(0), tasks.size(), [&](size_t ti) {
    const Task& tk = tasks[ti];
    Site S = S0;  // own copy: the observations are replaced by synthetic ones
    Pcg64 rng((uint64_t)tk.seed);
    const auto xt = truth(tk.name);
    Mat2 St = S.run(S.theta(xt));
    std::vector<double> n1(nt), n2(nt), n3(nt * N);
    for (auto& v : n1) v = np_standard_normal(rng);
    for (auto& v : n2) v = np_standard_normal(rng);
    for (auto& v : n3) v = np_standard_normal(rng);
    for (size_t i = 0; i < nt; ++i)
      for (int j = 0; j < N; ++j) {
        const double noise = tk.fac * ((cfg.twin_common * n1[i] + (cfg.twin_rotation * n2[i]) * SC[j]) + cfg.twin_transect * n3[i * N + j]);
        S.obs(i, j) = std::isfinite(S0.obs(i, j)) ? ((St(i, j) + G_SETUP * S.w[i]) + TREND * S.ty[i]) + noise : std::nan("");
      }
    auto f = [&](const std::vector<double>& x) { return S.cost(x); };
    OptResult res = de_fit(f, 4, 10, 40, 1e-4, (uint64_t)tk.seed);
    OptResult best = nelder_mead(f, res.x, 400, 1e-4, 1e-5);
    std::vector<double> x = best.fun < res.fun ? best.x : res.x;
    Mat2 Sm = S.run(S.theta(x));
    Linear lin = S.linear(Sm, S.m_cal);
    const Mat2 ZERO = S.zero();
    auto [At, Rt] = S.modes(St);
    auto [Am, Rm] = S.modes(Sm);
    std::vector<uint8_t> v(nt);
    for (size_t i = 0; i < nt; ++i) v[i] = S.m_val[i] && std::isfinite(At[i]);
    double setup = 0.0;
    for (auto& [k, b] : lin.beta)
      if (k == "setup") setup = b;
    Json o = Json::object();
    o["truth"] = tk.name;
    o["noise_factor"] = tk.fac;
    o["seed"] = tk.seed;
    o["x_true"] = floats(xt);
    o["x_fit"] = floats(x);
    o["setup_fit"] = setup;
    o["cost_fit"] = std::min(best.fun, res.fun);
    o["cost_truth"] = f(xt);
    o["val_rmse_model"] = S.rmse(S.predict(Sm, lin), S.m_val);
    o["val_rmse_no_dynamics"] = S.rmse(S.predict(ZERO, S.linear(ZERO, S.m_cal)), S.m_val);
    o["val_rmse_truth"] = S.rmse(S.predict(St, S.linear(St, S.m_cal)), S.m_val);
    o["r_mean_state"] = np_corr(select(At, v), select(Am, v));
    o["r_rot_state"] = np_corr(select(Rt, v), select(Rm, v));
    o["sd_true_mean"] = np_std(select(At, v));
    o["sd_true_rot"] = np_std(select(Rt, v));
    R[ti] = o;
    std::printf("twin %s noise %.1f seed %d: cost fit %.3f truth %.3f | kappa fit %.0f\n", tk.name.c_str(), tk.fac, tk.seed,
                o.at("cost_fit").num(), o.at("cost_truth").num(), x[3]);
    std::fflush(stdout);
  });

  Json summ = Json::object();
  for (auto& [n, xt] : TRUTH)
    for (double fac : {1.0, 0.5}) {
      std::vector<const Json*> r;
      for (auto& x : R)
        if (x.at("truth").str() == n && x.at("noise_factor").num() == fac) r.push_back(&x);
      std::vector<double> mn(4, HUGE_VAL), mx(4, -HUGE_VAL);
      for (auto* x : r)
        for (int k = 0; k < 4; ++k) {
          const double v = x->at("x_fit")[k].num();
          mn[k] = std::min(mn[k], v);
          mx[k] = std::max(mx[k], v);
        }
      auto g = [&](const char* key) {
        Json a = Json::array();
        for (auto* x : r) a.push(py_round(x->at(key).num(), 3));
        return a;
      };
      Json s = Json::object();
      s["x_true"] = floats(xt);
      s["fit_min"] = floats(mn);
      s["fit_max"] = floats(mx);
      for (const char* k : {"val_rmse_model", "val_rmse_no_dynamics", "val_rmse_truth", "r_mean_state", "r_rot_state", "setup_fit"})
        s[k] = g(k);
      s["sd_true_mean"] = r[0]->at("sd_true_mean");
      s["sd_true_rot"] = r[0]->at("sd_true_rot");
      char key[64];
      std::snprintf(key, sizeof key, "%s_noise%s", n.c_str(), fac == 1.0 ? "1.0" : "0.5");
      summ[key] = s;
    }
  Json out = Json::object();
  Json sig = Json::object();
  sig["common"] = cfg.twin_common;
  sig["rotation"] = cfg.twin_rotation;
  sig["transect"] = cfg.twin_transect;
  out["noise_sd_m"] = sig;
  out["setup_true"] = G_SETUP;
  Json runs = Json::array();
  for (auto& x : R) runs.push(x);
  out["runs"] = runs;
  out["summary"] = summ;
  out["seconds"] = py_round(wall_seconds() - t0, 1);
  out.save(cfg.path(cfg.out + "/twin.json"));
  std::printf("%s\n", summ.dump(1).c_str());
  return 0;
}

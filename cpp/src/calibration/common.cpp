#include "coast/calibration/common.hpp"

#include <cmath>
#include <cstdlib>

#include "coast/stats.hpp"

namespace coast::cal {

int sobol_popsize(int popsize, int d) {
  int np = 1;
  while (np < popsize * d) np *= 2;
  return (np + d - 1) / d;
}

OptResult de_fit(const Objective& f, int d, int popsize, int maxiter, double tol, uint64_t seed,
                 const std::vector<double>* x0) {
  std::vector<double> lo(LO, LO + d), hi(HI, HI + d);
  DEOptions o;
  o.popsize = sobol_popsize(popsize, d);
  o.maxiter = maxiter;
  o.tol = tol;
  o.seed = seed;
  o.x0 = x0;
  return differential_evolution(f, lo, hi, o);
}

Json scores(const Site& S, const Mat2& pred, const std::vector<uint8_t>& mask, const std::vector<double>& off) {
  auto [Ao, Ro] = S.modes(S.obs, &off);
  auto [Ap, Rp] = S.modes(pred, &off);
  std::vector<uint8_t> m(S.nt());
  for (size_t i = 0; i < S.nt(); ++i) m[i] = mask[i] && std::isfinite(Ao[i]) && std::isfinite(Ap[i]);
  auto ao = select(Ao, m), ap = select(Ap, m), ro = select(Ro, m), rp = select(Rp, m);
  auto cc = [](const std::vector<double>& x, const std::vector<double>& y) {
    return np_std(y) > 1e-9 ? np_corr(x, y) : std::nan("");
  };
  auto rms = [](const std::vector<double>& a, const std::vector<double>& b) {
    std::vector<double> d(a.size());
    for (size_t i = 0; i < a.size(); ++i) d[i] = (a[i] - b[i]) * (a[i] - b[i]);
    return std::sqrt(np_mean(d));
  };
  Json j = Json::object();
  j["n_scenes"] = (long long)count(m);
  j["rmse_field"] = S.rmse(pred, mask);
  j["rmse_mean"] = rms(ao, ap);
  j["r_mean"] = cc(ao, ap);
  j["rmse_rot"] = rms(ro, rp);
  j["r_rot"] = cc(ro, rp);
  j["sd_obs_mean"] = np_std(ao);
  j["sd_obs_rot"] = np_std(ro);
  return j;
}

std::vector<Baseline> baselines(const Site& S, const std::vector<uint8_t>& mask_fit, const std::vector<double>* weights) {
  std::vector<Baseline> out;
  Mat2 zero = S.zero();
  for (auto& [name, use] : S.cfg.baselines) {
    Linear lin = S.linear_use(zero, mask_fit, use, weights);
    out.push_back({name, S.predict(zero, lin), lin});
  }
  return out;
}

Json beta_json(const Linear& lin) {
  Json j = Json::object();
  for (auto& [k, b] : lin.beta) j[k] = b;
  return j;
}

Json floats(const std::vector<double>& v) {
  Json j = Json::array();
  for (double x : v) j.push(Json(x));
  return j;
}

}  // namespace coast::cal

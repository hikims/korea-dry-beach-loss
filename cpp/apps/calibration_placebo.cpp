// Placebo test of the hindcast skill (port of calibration/placebo.py): the calibrated model is driven by the waves
// of other years (the record shifted by whole years, so that the seasonal cycle is kept) and scored against the same
// observations. Also: rotation skill as a function of the longshore coefficient.
//   calibration_placebo [--site NAME]     reads <out>/calibration_base.*, writes <out>/placebo.json
// Shifts and kappa values run as parallel TBB tasks.
#include <tbb/parallel_for.h>

#include <cmath>
#include <cstdio>
#include <string>

#include "coast/calibration/common.hpp"
#include "coast/calibration/site.hpp"
#include "coast/model.hpp"
#include "coast/stats.hpp"

using namespace coast;
using namespace coast::cal;

int main(int argc, char** argv) {
  SiteCfg cfg = site_from_args(argc, argv);
  const Site S0(cfg);
  Json c = Json::load(cfg.path(cfg.out + "/calibration_base.json"));
  std::vector<double> th;
  for (int k = 0; k < 5; ++k) th.push_back(c.at("theta").at(NAMES[k]).num());
  std::vector<double> off0;
  if (S0.use.empty()) off0 = S0.linear(S0.zero(), S0.m_cal).off;
  else off0 = load_npz(cfg.path(cfg.out + "/calibration_base.npz")).at("off0").as<double>();
  auto [Ao, Ro] = S0.modes(S0.obs, &off0);
  const int n0 = S0.nspin;
  const int NYR = (int)std::nearbyint(HOURS_PER_YEAR / DTF);
  std::vector<uint8_t> all(S0.nt());
  for (size_t i = 0; i < S0.nt(); ++i) all[i] = S0.m_cal[i] || S0.m_val[i];
  const std::pair<const char*, const std::vector<uint8_t>*> PER[3] = {{"cal", &S0.m_cal}, {"val", &S0.m_val}, {"all", &all}};

  auto score = [&](const Site& S, const std::vector<double>& theta) {
    Mat2 Sm = S.run(theta);
    Mat2 pred = S.predict(Sm, S.linear(Sm, S.m_cal));
    auto [Ap, Rp] = S.modes(pred, &off0);
    Json out = Json::object();
    for (auto& [name, mk] : PER) {
      std::vector<uint8_t> m(S.nt());
      for (size_t i = 0; i < S.nt(); ++i) m[i] = (*mk)[i] && std::isfinite(Ao[i]) && std::isfinite(Ap[i]);
      auto ao = select(Ao, m), ap = select(Ap, m), ro = select(Ro, m), rp = select(Rp, m);
      std::vector<double> d1(ao.size()), d2(ao.size());
      for (size_t i = 0; i < ao.size(); ++i) {
        d1[i] = (ao[i] - ap[i]) * (ao[i] - ap[i]);
        d2[i] = (ro[i] - rp[i]) * (ro[i] - rp[i]);
      }
      Json j = Json::object();
      j["rmse_field"] = S.rmse(pred, *mk);
      j["rmse_mean"] = std::sqrt(np_mean(d1));
      j["r_mean"] = np_corr(ao, ap);
      j["rmse_rot"] = std::sqrt(np_mean(d2));
      j["r_rot"] = np_std(rp) > 1e-9 ? np_corr(ro, rp) : std::nan("");
      out[name] = j;
    }
    return out;
  };

  Json res = Json::object();
  res["true"] = score(S0, th);
  const int nyears = int((S0.E.size() - n0) / NYR);
  std::vector<Json> sh(nyears);
  tbb::parallel_for(1, nyears, [&](int k) {
    Site S = S0;
    // forcing shifted by k years (circular within the record), with the same spin-up construction
    const size_t n = S0.E.size() - n0, r = (size_t(k) * NYR) % n;
    std::vector<double> E(n), P(n);
    for (size_t i = 0; i < n; ++i) {
      E[(i + r) % n] = S0.E[n0 + i];
      P[(i + r) % n] = S0.phi0[n0 + i];
    }
    S.E.assign(E.begin(), E.begin() + n0);
    S.E.insert(S.E.end(), E.begin(), E.end());
    S.phi0.assign(P.begin(), P.begin() + n0);
    S.phi0.insert(S.phi0.end(), P.begin(), P.end());
    sh[k] = score(S, th);
  });
  Json shifts = Json::object();
  for (int k = 1; k < nyears; ++k) shifts[std::to_string(k)] = sh[k];
  res["shifts"] = shifts;
  for (const char* per : {"cal", "val", "all"})
    for (const char* key : {"rmse_field", "rmse_mean", "r_mean", "rmse_rot", "r_rot"}) {
      std::vector<double> v;
      for (int k = 1; k < nyears; ++k) v.push_back(sh[k].at(per).at(key).num());
      const double t = res.at("true").at(per).at(key).num();
      std::vector<double> b(v.size());
      const bool lower = std::string(key).rfind("rmse", 0) == 0;
      for (size_t i = 0; i < v.size(); ++i) b[i] = lower ? (v[i] < t) : (v[i] > t);
      const double better = np_mean(b);
      Json j = Json::object();
      j["true"] = t;
      j["placebo_median"] = median(v);
      j["placebo_5"] = quantile(v, 0.05);
      j["placebo_95"] = quantile(v, 0.95);
      j["share_placebo_better"] = better;
      res[std::string(per) + "_" + key] = j;
      std::printf("%-4s %-10s true %6.2f | shifted years: median %6.2f (5-95 %%: %6.2f to %6.2f) | share of shifts doing better %.2f\n",
                  per, key, t, median(v), quantile(v, 0.05), quantile(v, 0.95), better);
    }
  // rotation skill against the longshore coefficient (other parameters as calibrated)
  const auto kaps = logspace(std::log10(32.0), std::log10(30000.0), 13);
  std::vector<Json> ks(kaps.size());
  tbb::parallel_for(size_t(0), kaps.size(), [&](size_t i) {
    std::vector<double> x = th;
    x[3] = kaps[i];
    Json s_ = score(S0, x);
    Json j = Json::object();
    j["kappa"] = kaps[i];
    j["K"] = kaps[i] / 25780.0;
    for (const char* p : {"cal", "val"})
      for (const char* k : {"rmse_rot", "r_rot", "rmse_field"}) j[std::string(p) + "_" + k] = s_.at(p).at(k);
    ks[i] = j;
  });
  Json kj = Json::array();
  for (auto& j : ks) {
    kj.push(j);
    std::printf("kappa %8.0f K %.4f | cal rot rmse %.2f r %.2f field %.2f | val rot rmse %.2f r %.2f field %.2f\n",
                j.at("kappa").num(), j.at("K").num(), j.at("cal_rmse_rot").num(), j.at("cal_r_rot").num(),
                j.at("cal_rmse_field").num(), j.at("val_rmse_rot").num(), j.at("val_r_rot").num(), j.at("val_rmse_field").num());
  }
  res["kappa_scan"] = kj;
  res.save(cfg.path(cfg.out + "/placebo.json"));
  return 0;
}

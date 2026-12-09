// Calibration of the shoreline PDE on the calibration period and blind test (port of calibration/calibrate.py).
//   calibration_calibrate [--site gungchon|mangsang] TAG [--eval]
//     TAG base   linear part = the site's regressors (gungchon: trend + set-up, mangsang: set-up)
//         sun    + illumination term          trend  + linear trend          free  wave-angle offset delta free
//     --eval     no optimisation: re-evaluate the theta stored in <out>/calibration_TAG.json (verification)
// Writes <out>/calibration_TAG.json and .npz (same keys as the Python version).
#include <tbb/parallel_for.h>

#include <algorithm>
#include <cstdio>
#include <string>

#include "coast/calibration/common.hpp"
#include "coast/calibration/site.hpp"
#include "coast/stats.hpp"

using namespace coast;
using namespace coast::cal;

int main(int argc, char** argv) {
  SiteCfg cfg = site_from_args(argc, argv);
  std::string tag = "base";
  bool eval = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--eval") eval = true;
    else tag = a;
  }
  const double t0 = wall_seconds();
  Site S(cfg);
  if (tag.find("sun") != std::string::npos) S.use.push_back("sun");
  if (tag.find("trend") != std::string::npos && std::find(S.use.begin(), S.use.end(), "trend") == S.use.end())
    S.use.insert(S.use.begin(), "trend");
  const int nfree = tag.find("free") != std::string::npos ? 5 : 4;
  std::printf("site %s | scenes: cal %zu, val %zu, post %zu; transects %d; delta0 %.2f deg\n", cfg.key.c_str(),
              count(S.m_cal), count(S.m_val), count(S.m_post), S.N, S.delta0);
  std::fflush(stdout);
  auto obj = [&](const std::vector<double>& x) { return S.cost(x); };

  std::vector<double> x;
  double c;
  if (eval) {
    Json old = Json::load(cfg.path(cfg.out + "/calibration_" + tag + ".json"));
    for (int k = 0; k < nfree; ++k) x.push_back(old.at("theta").at(NAMES[k]).num());
    c = S.cost(x);
    std::printf("eval: stored cost %.17g, recomputed %.17g\n", old.at("cost").num(), c);
  } else {
    // global search (differential evolution) followed by local searches from the global result and from a grid of
    // other starting points; the cost surface is flat and has several shallow minima
    OptResult de = de_fit(obj, nfree, 24, 90, 1e-4, 1);
    std::printf("differential evolution: cost %.4f after %d evaluations (%.0f s)\n", de.fun, de.nfev, wall_seconds() - t0);
    std::fflush(stdout);
    std::vector<std::vector<double>> starts{de.x};
    const double ys[3][3] = {{-0.02, -0.25, -0.6}, {-0.01, -0.5, -0.25}, {-0.04, -0.02, -0.02}};
    for (auto& y : ys)
      for (double kap : {60.0, 180.0, 600.0, 2000.0}) {
        std::vector<double> s0{y[0], y[1], y[2], kap};
        for (int k = 4; k < nfree; ++k) s0.push_back(S.delta0);
        starts.push_back(s0);
      }
    std::vector<OptResult> cand(starts.size());
    tbb::parallel_for(size_t(0), starts.size(), [&](size_t i) { cand[i] = nelder_mead(obj, starts[i], 600, 1e-4, 1e-6); });
    cand.push_back(de);
    size_t ib = 0;
    for (size_t i = 1; i < cand.size(); ++i)
      if (cand[i].fun < cand[ib].fun) ib = i;
    x = cand[ib].x;
    c = cand[ib].fun;
    std::vector<double> cs;
    for (auto& r : cand) cs.push_back(r.fun);
    std::sort(cs.begin(), cs.end());
    std::printf("local minima found (cost):");
    for (double v : cs) std::printf(" %.2f", v);
    std::printf("\n");
  }
  std::vector<double> th = S.theta(x);
  std::printf("cost %.4f | a %.5g c_ero %.5g c_acc %.5g kappa %.5g delta %.5g | %.0f s\n", c, th[0], th[1], th[2], th[3],
              th[4], wall_seconds() - t0);
  Mat2 Sm = S.run(th);
  Linear lin = S.linear(Sm, S.m_cal);
  Mat2 pred = S.predict(Sm, lin);
  auto base = baselines(S, S.m_cal);
  const std::vector<double>& off0 = base[0].lin.off;  // transect means of the calibration period

  Json out = Json::object();
  out["tag"] = tag;
  Json jt = Json::object();
  for (int k = 0; k < 5; ++k) jt[NAMES[k]] = th[k];
  out["theta"] = jt;
  out["cost"] = c;
  out["delta_fixed"] = nfree == 4;
  out["K_cerc"] = th[3] / 25780.0;
  out["linear"] = beta_json(lin);
  Json regs = Json::array();
  for (auto& u : S.use) regs.push(Json(u));
  out["regressors"] = regs;
  Json bl = Json::object();
  for (auto& b : base) bl[b.name] = beta_json(b.lin);
  out["baseline_linear"] = bl;
  out["n_cal"] = (long long)count(S.m_cal);
  out["n_val"] = (long long)count(S.m_val);
  out["n_post"] = (long long)count(S.m_post);
  const std::pair<const char*, const std::vector<uint8_t>*> periods[3] = {{"cal", &S.m_cal}, {"val", &S.m_val}, {"post", &S.m_post}};
  for (auto& [per, mask] : periods) {
    if (count(*mask) == 0) continue;
    out[std::string("model_") + per] = scores(S, pred, *mask, off0);
    for (auto& b : base) out[b.name + "_" + per] = scores(S, b.pred, *mask, off0);
    const Json& m = out[std::string("model_") + per];
    std::printf("%s model rmse_field %.2f rmse_mean %.2f r_mean %.2f rmse_rot %.2f r_rot %.2f\n", per,
                m.at("rmse_field").num(), m.at("rmse_mean").num(), m.at("r_mean").num(), m.at("rmse_rot").num(),
                m.at("r_rot").num());
  }
  out.save(cfg.path(cfg.out + "/calibration_" + tag + ".json"));
  Npz z;
  z.add("theta", th);
  npz_add(z, "pred", pred);
  npz_add(z, "S", Sm);
  z.add("off", lin.off);
  z.add("off0", off0);
  npz_add_hours(z, "t", S.t);
  npz_add(z, "obs", S.obs);
  z.add("s", S.s);
  z.add("w", S.w);
  z.add("sun", S.reg.at("sun"));
  for (auto& b : base) npz_add(z, "base_" + b.name, b.pred);
  z.save(cfg.path(cfg.out + "/calibration_" + tag + ".npz"));
  std::printf("seconds %.1f\n", wall_seconds() - t0);
  return 0;
}

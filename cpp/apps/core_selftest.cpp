// Writes reference outputs of the core library to cpp/tests/out/core_selftest.npz; tests/check_core.py compares
// them with the former numba/numpy/scipy implementation.
#include <cstdio>
#include <filesystem>

#include "coast/climate.hpp"
#include "coast/json.hpp"
#include "coast/model.hpp"
#include "coast/paths.hpp"
#include "coast/rng.hpp"
#include "coast/stats.hpp"
#include "coast/waves.hpp"

using namespace coast;

int main() {
  const std::string root = project_root();
  std::filesystem::create_directories(root + "/cpp/tests/out");
  Npz z;
  Params p = Params::defaults();
  WaveVec w = wave_vector(p);
  const int steps_y = int(HOURS_PER_YEAR / 3.0);
  const int nsteps = 8 * steps_y;
  Forcing f = make_forcing(nsteps, 3.0, 5000, w, nullptr, nullptr, -5 * steps_y * 3.0);
  z.add("E", f.E);
  z.add("phi", f.phi);
  std::vector<double> cat;
  for (auto& c : f.cat) cat.insert(cat.end(), c.begin(), c.end());
  z.add("cat", cat, {f.cat.size(), 4});

  Coefs c{p.at("Dc"), p.at("kappa"), p.at("a"), p.at("b"), p.at("c_ero"), p.at("c_acc")};
  const int n2 = 2 * steps_y;
  std::vector<double> E2(f.E.begin(), f.E.begin() + n2), P2(f.phi.begin(), f.phi.begin() + n2);
  std::vector<double> Barr(n2 + 1);
  for (int i = 0; i <= n2; ++i) Barr[i] = 0.001 * i;
  auto o = solve_single(std::vector<double>(40, 0.0), E2, P2, Barr, 3.0, 50.0, c, 0.4, 8);
  npz_add(z, "solve", o);
  auto osh = solve_single_sh(std::vector<double>(40, 0.0), E2, P2, Barr, 3.0, 50.0, c, 0.4, 8, 300.0, 0.02, 1,
                             std::sqrt(2.0) * 0.5 / 0.02);
  npz_add(z, "solve_sh", osh);
  auto e = run_ensemble(4, 3, 1, 900, 40, 2000.0, c, 3.0, w, {1.0, 1.0, 1.0}, {1.0, 1.02, 1.05}, 0.4);
  npz_add(z, "ens_mean", e.mean);
  npz_add(z, "ens_smin", e.smin);
  npz_add(z, "ens_imin", e.imin);
  npz_add(z, "ens_amp1", e.amp1);
  auto es = run_ensemble_sh(4, 3, 1, 900, 40, 2000.0, c, 3.0, w, 0.4, 300.0, 0.02, 1, std::sqrt(2.0) * 0.5 / 0.02);
  npz_add(z, "ensh_smin", es.smin);
  npz_add(z, "ensh_prof", es.prof);

  // numpy Generator streams
  Pcg64 g(20261207);
  std::vector<int64_t> ints(3 * 10);
  for (auto& x : ints) x = g.integers(0, 41);
  z.add("ints", ints, {3, 10});
  Pcg64 g1(1);
  std::vector<double> uni(5);
  for (auto& x : uni) x = g1.random();
  z.add("uni", uni);

  // ERA5 forcing for Mangsang
  Json T = Json::load(root + "/calibration/out_mangsang/transects.json");
  const double az = T.at("normal_azimuth_deg").num();
  WaveRecord wr = read_wave_csv(root + "/calibration/data/waves_era5.csv");
  ModelForcing mf = load_forcing(wr, az, 3.0);
  z.add("mf_E", mf.E);
  z.add("mf_phi", mf.phi);
  z.add("mf_H0", mf.H0);
  z.add("mf_T", mf.T);
  z.add("mf_time", mf.time);
  z.scalar("delta0", zero_drift_offset(mf.E, mf.phi));
  z.add("tip3", depth_angle_series(wr, az, 3.0, 0.0));

  Climate cl(root + "/projection/data/ar6");
  auto r = cl.rise("mukho", "ssp245", {2030.5, 2050.5, 2100.5}, {0.005, 0.05, 0.3, 0.5, 0.9, 0.995});
  npz_add(z, "rise", r);
  std::vector<double> pp = {1e-10, 0.001, 0.05, 0.17, 0.5, 0.83, 0.95, 0.999};
  std::vector<double> zz;
  for (double x : pp) zz.push_back(norm_ppf(x));
  z.add("ppf", zz);
  z.save(root + "/cpp/tests/out/core_selftest.npz");
  std::printf("wrote cpp/tests/out/core_selftest.npz\n");
}

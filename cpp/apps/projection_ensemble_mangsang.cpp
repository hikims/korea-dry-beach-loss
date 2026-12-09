// Port of projection/ensemble_mangsang.py: wave-driven shoreline fluctuations at Mangsang-Okgye for 2026-2100 in the
// Bruun frame (no sea-level rise), ERA5 wave years re-ordered at random, three parameter sets.
// Writes projection/out/ens_{calibrated,rotation,idealised}.npz (smin, smean float32 (M, 75, N)) and
// out/ensemble_meta.json.   usage: projection_ensemble_mangsang [M=500]
#include <chrono>
#include <cstdio>

#include "coast/projection/common.hpp"

using namespace coast;
using namespace coast::proj;

int main(int argc, char** argv) {
  const size_t M = argc > 1 ? std::stoul(argv[1]) : 500;
  Mangsang S;
  const auto order = S.order(M);
  std::printf("N %d dy %.0f Dc %.1f b %.3f delta %.2f | wave years %d | members %zu\n", S.N, S.dy, DC, B_EQ, S.delta0,
              S.wy.nwy, M);
  Json meta = Json::object();
  Json yrs = Json::array();
  for (int y = Y0; y <= Y1; ++y) yrs.push(Json(y));
  meta["years"] = yrs;
  meta["members"] = Json((long long)M);
  meta["wave_years"] = Json(S.wy.nwy);
  meta["spin_years"] = Json(SPIN);
  Json sets = Json::object();
  for (auto& p : S.sets) sets[p.name] = Json(std::vector<double>{p.a, p.ce, p.ca, p.kappa});
  meta["sets"] = sets;
  meta["stats"] = Json::object();
  const size_t N = S.N, Y = NYEARS;
  for (auto& p : S.sets) {
    auto t0 = std::chrono::steady_clock::now();
    Coefs c{DC, p.kappa, p.a, B_EQ, p.ce, p.ca};
    auto r = year_ensemble(S.wy.Ey, S.wy.Py, order, S.N, S.dy, c, DTF, SPIN);
    auto ref = mean_lead_f32(r.smean.data(), M * Y, N);
    for (size_t k = 0; k < r.smin.v.size(); ++k) {
      r.smin.v[k] -= ref[k % N];
      r.smean.v[k] -= ref[k % N];
    }
    // statistics as numpy computes them on the float32 arrays
    auto am = mean_last_f32(r.smean.data(), M * Y, N);  // (M, Y)
    auto x = np_linspace(-0.5, 0.5, N);
    std::vector<double> xx(N), rot(M * Y), tmp(N);
    for (size_t i = 0; i < N; ++i) xx[i] = x[i] * x[i];
    const double sxx = pairwise_sum(xx.data(), N);
    for (size_t k = 0; k < M * Y; ++k) {
      for (size_t i = 0; i < N; ++i) tmp[i] = double(r.smean.v[k * N + i]) * x[i];
      rot[k] = pairwise_sum(tmp.data(), N) / sxx;
    }
    auto sdl = std_lead_f32(r.smean.data(), M * Y, N);
    std::vector<float> ends;
    ends.reserve(M * Y * 2);
    for (size_t k = 0; k < M * Y; ++k) {
      ends.push_back(r.smin.v[k * N + 3]);
      ends.push_back(r.smin.v[k * N + N - 4]);
    }
    // am[:, -10:].mean(): numpy copies the strided slice to a buffer and sums it pairwise
    std::vector<float> bl, bf;
    for (size_t m = 0; m < M; ++m)
      for (int k = 0; k < 10; ++k) {
        bl.push_back(am[m * Y + Y - 10 + k]);
        bf.push_back(am[m * Y + k]);
      }
    const float drift = mean_f32(bl.data(), bl.size()) - mean_f32(bf.data(), bf.size());
    Json st = Json::object();
    st["sd_annual_mean_alongshore"] = Json(double(std_f32(am.data(), am.size())));
    st["sd_annual_rotation"] = Json(np_std(rot));
    st["sd_annual_mean_local"] = Json(double(mean_f32(sdl.data(), N)));
    st["median_annual_min_local"] = Json(double(median_f32(r.smin.v)));
    st["p01_annual_min_local"] = Json(double(quantile_f32(r.smin.v, 0.01)));
    st["median_annual_min_ends"] = Json(double(median_f32(ends)));
    st["drift_first_last_decade"] = Json(double(drift));
    meta["stats"][p.name] = st;
    Npz z;
    npz_add(z, "smin", r.smin);
    npz_add(z, "smean", r.smean);
    z.save(outdir() + "/ens_" + p.name + ".npz");
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%-10s %.0f s |", p.name.c_str(), sec);
    for (auto& kv : st.items()) std::printf(" %s %.2f", kv.first.c_str(), kv.second.num());
    std::printf("\n");
    std::fflush(stdout);
  }
  meta.save(outdir() + "/ensemble_meta.json");
}

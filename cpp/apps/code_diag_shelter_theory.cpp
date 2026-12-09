// Where the sheltered first-passage theory loses accuracy: stationary crossing statistics of long simulations
// (port of code/diag_shelter_theory.py). For each case 240 members x 30 yr without sea-level rise are run and the
// down-crossings of the alongshore minimum are (i) counted, (ii) merged when closer than 3 or 10 days,
// (iii) classified by the number of storms active at the crossing time, and (iv) reduced to a first-passage rate.
// Reads code/out/params.json, shelter.json, shelter_theory.npz; writes code/out/shelter_theory_diag.json.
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
  const Json sh = Json::load(od + "/shelter.json");
  NpzMap th = load_npz(od + "/shelter_theory.npz");
  const int N = int(p.at("N"));
  const double L = p.at("L"), dtf = p.at("dtf"), dy = L / N, tb = p.at("tan_beta");
  const WaveVec w = wave_vector(p);
  const int spy = int(HOURS_PER_YEAR / dtf);
  const int M = 240, NY = 30, SP = 2;
  const std::vector<double> bars = {20.0, 25.0, 30.0, 35.0, 40.0};
  const std::vector<double> GAPS = {0.0, 3.0, 10.0};
  const size_t nb = bars.size(), ng = GAPS.size();
  Json res = Json::object();
  res["bars"] = bars;
  res["years"] = M * NY;
  res["gaps_days"] = GAPS;
  auto T0 = std::chrono::steady_clock::now();
  for (const std::string name : {"base", "E", "EG", "EG_600"}) {
    const Json& c = sh.at(name);
    const Coefs cf{p.at("Dc"), p.at("kappa"), p.at("a"), c.at("b").num(), p.at("c_ero"), p.at("c_acc")};
    const double ell = c.at("ell").num(), eps2 = c.at("eps2").num();
    const int mode = int(c.at("mode").integer());
    struct Member {
      std::vector<double> cnt, nact, first, expo;  // per member contributions
    };
    std::vector<Member> mem(M);
    tbb::parallel_for(0, M, [&](int m) {
      const int ns = (NY + SP) * spy;
      Forcing f = make_forcing(ns, dtf, uint32_t(20000 + m), w, nullptr, nullptr, 0.0);
      std::vector<double> S(N, 0.0), Kd(N, 1.0), psi0, psiL, Mn(ns);
      ShelterStepper st(N, dy, cf, 0.4, eps2);
      ray_angles(N, N * dy, ell, psi0, psiL);
      for (int n = 0; n < ns; ++n) {  // solve_single_sh with every = 1, keeping only the alongshore minimum
        kd_profile(Kd.data(), N, f.E[n], f.phi[n], psi0.data(), psiL.data(), ell, tb, mode);
        st.step(S.data(), Kd.data(), f.E[n], f.phi[n], 0.0, 0.0, dtf);  // = step_block_sh (bit-identical)
        Mn[n] = *std::min_element(S.begin(), S.end());
      }
      Member& r = mem[m];
      r.cnt.assign(ng * nb, 0.0);
      r.nact.assign(nb * 3, 0.0);
      r.first.assign(nb, 0.0);
      r.expo.assign(nb, 0.0);
      for (size_t j = 0; j < nb; ++j) {
        const double bj = bars[j];
        std::vector<long> k;
        for (int n = 1; n < ns; ++n)
          if (Mn[n] < -bj && Mn[n - 1] >= -bj && n >= SP * spy) k.push_back(n);
        if (!k.empty()) {
          for (size_t g = 0; g < ng; ++g) {
            long extra = 0;
            for (size_t q = 1; q < k.size(); ++q) extra += double(k[q] - k[q - 1]) * dtf / 24.0 > GAPS[g];
            r.cnt[g * nb + j] = double(1 + extra);
          }
          r.first[j] = 1.0;
          r.expo[j] = double(k[0] - SP * spy) * dtf / HOURS_PER_YEAR;
          for (long kk : k) {  // storms within three widths of their peak
            int na = 0;
            for (auto& ct : f.cat) {
              const double zz = (double(kk + 1) * dtf - ct[0]) / ct[2];
              na += (zz > -3.0) && (zz < 3.0);
            }
            r.nact[j * 3 + std::min(na, 2)] += 1;
          }
        } else {
          r.expo[j] = NY;
        }
      }
    });
    std::vector<double> cnt(ng * nb, 0.0), nact(nb * 3, 0.0), first(nb, 0.0), expo(nb, 0.0);
    for (int m = 0; m < M; ++m) {  // accumulate in member order, as the Python loop
      for (size_t q = 0; q < cnt.size(); ++q) cnt[q] += mem[m].cnt[q];
      for (size_t q = 0; q < nact.size(); ++q) nact[q] += mem[m].nact[q];
      for (size_t j = 0; j < nb; ++j) {
        first[j] += mem[m].first[j];
        expo[j] += mem[m].expo[j];
      }
    }
    const double my = double(M * NY);
    auto row = [&](size_t g) {
      std::vector<double> v(nb);
      for (size_t j = 0; j < nb; ++j) v[j] = cnt[g * nb + j] / my;
      return v;
    };
    std::vector<double> fpr(nb), s0(nb), s1(nb), s2(nb), c0(nb);
    for (size_t j = 0; j < nb; ++j) {
      fpr[j] = first[j] / expo[j];
      const double tot = std::max(nact[j * 3] + nact[j * 3 + 1] + nact[j * 3 + 2], 1.0);
      s0[j] = nact[j * 3] / tot;
      s1[j] = nact[j * 3 + 1] / tot;
      s2[j] = nact[j * 3 + 2] / tot;
      c0[j] = cnt[j];
    }
    const auto bgrid = th.at("bgrid").as<double>(), bar_c = th.at("bar_c").as<double>();
    const auto haz = th.at("haz_" + name).as<double>(), hazc = th.at("hazc_" + name).as<double>();
    const auto nu = th.at("nu_" + name).as<double>();
    std::vector<double> tr(nb), tf(nb), tn(nb), rr(nb), rf(nb);
    const auto ra = row(0);
    for (size_t j = 0; j < nb; ++j) {
      tr[j] = np_interp(bars[j], bgrid, haz);
      tf[j] = np_interp(bars[j], bgrid, hazc);
      tn[j] = np_interp(bars[j], bar_c, nu);
      rr[j] = tr[j] / ra[j];
      rf[j] = tf[j] / fpr[j];
    }
    Json r = Json::object();
    r["rate_all"] = ra;
    r["rate_merged_3d"] = row(1);
    r["rate_merged_10d"] = row(2);
    r["count_all"] = c0;
    r["first_passage_rate"] = fpr;
    r["first_hits"] = first;
    r["share_no_storm"] = s0;
    r["share_one_storm"] = s1;
    r["share_two_or_more"] = s2;
    r["theory_rate"] = tr;
    r["theory_first_passage_rate"] = tf;
    r["theory_nu"] = tn;
    r["ratio_rate"] = rr;
    r["ratio_first_passage"] = rf;
    res[name] = r;
    std::printf("%s %s\n", name.c_str(), r.dump(0).c_str());
    std::fflush(stdout);
  }
  res.save(od + "/shelter_theory_diag.json");
  std::printf("finished in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count());
  return 0;
}

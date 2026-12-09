// Port of projection/struct_mangsang.py: Mangsang-Okgye with the two harbour breakwaters and structural measures
// built in 2030 on the north-western stretch (alongshore 150-2000 m).
//   projection_struct_mangsang verify            checks of the code (printed)
//   projection_struct_mangsang run [M]           ensembles for all sets, measures, variants -> out/struct/
//   projection_struct_mangsang matched [M]       measures with the closures moved towards the measurements
//   projection_struct_mangsang extra [M] [set]   sensitivity of the detached-breakwater result
#include <chrono>
#include <cstdio>

#include <tbb/parallel_for.h>

#include "coast/paths.hpp"
#include "coast/projection/common.hpp"
#include "coast/projection/structures.hpp"

using namespace coast;
using namespace coast::proj;

namespace {
constexpr int BUILD = 2030;
constexpr double K2K1 = 0.5, ZLO = 150.0, ZHI = 2000.0;
const std::string OUT = outdir() + "/struct";

struct Measure {
  std::string key, label;
  Layout st;
};
std::vector<Measure> measures() {
  return {{"detached", "detached breakwaters 200 m, gaps 200 m, 150 m offshore", detached(200.0, 200.0, 150.0, 0.0)},
          {"submerged", "submerged breakwaters, same layout, transmission 0.6", detached(200.0, 200.0, 150.0, 0.6)},
          {"reef", "submerged breakwaters 300 m, gaps 100 m, transmission 0.6", detached(300.0, 100.0, 150.0, 0.6)},
          {"groynes", "groynes 100 m every 400 m", groynes(100.0, 400.0)},
          {"groynes200", "groynes 200 m every 600 m", groynes(200.0, 600.0)}};
}

double secs(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

struct Setup {
  Mangsang S;
  size_t M;
  Nd<int64_t> order, ospin, orec;
  explicit Setup(size_t M_) : M(M_) {
    order = S.order(M);
    ospin = cols(order, 0, SPIN);
    orec = cols(order, SPIN, SPIN + NYEARS);
  }
  Table table(const Layout& st, int rule = 0, int N = 0, double dy = 0) {
    return make_table(st, S.wy.Ey, S.wy.Py, [&](double d) -> const Nd<double>& { return S.tip_angle(d); },
                      N ? N : S.N, dy ? dy : S.dy, rule);
  }
  StructEnsembleOut run(const Table& A, const Table& B, const Nd<int64_t>& od, const Nd<double>& S0, int ksw,
                        const ParamSet& p, const std::vector<double>& bA, const std::vector<double>& bB, double eps2,
                        bool store, double dy = 0, double ce = NAN, double ca = NAN, double kap = NAN) {
    return struct_ensemble(S.wy.Ey, S.wy.Py, A.K, B.K, od, S0, ksw, dy ? dy : S.dy, DC, std::isnan(kap) ? p.kappa : kap,
                           p.a, bA, bB, std::isnan(ce) ? p.ce : ce, std::isnan(ca) ? p.ca : ca, DTF, eps2, A.gf, A.gl,
                           B.gf, B.gl, TAN_BETA, store);
  }
};

// x - ref (float32) for (M, Y, N) arrays
Nd<float> minus_ref(const Nd<float>& a, const std::vector<float>& ref) {
  Nd<float> o = a;
  const size_t N = ref.size();
  for (size_t k = 0; k < o.v.size(); ++k) o.v[k] -= ref[k % N];
  return o;
}
Nd<int16_t> packed(const Nd<float>& a) {
  Nd<int16_t> o(a.shape);
  for (size_t k = 0; k < a.v.size(); ++k) o.v[k] = pack(a.v[k]);
  return o;
}
// (smean - ref).mean(axis=0): (Y, N) float32
Nd<float> mean_members(const Nd<float>& d) {
  const size_t M = d.dim(0), Y = d.dim(1), N = d.dim(2);
  auto v = mean_lead_f32(d.data(), M, Y * N);
  return Nd<float>({Y, N}, std::vector<float>(v.begin(), v.end()));
}
void save_npz(const std::string& path, const Nd<int16_t>& smin, const Nd<float>& mean, const std::vector<float>* ref,
              const double* k2k1 = nullptr) {
  Npz z;
  npz_add(z, "smin", smin);
  npz_add(z, "mean", mean);
  if (ref) z.add("ref", *ref);
  if (k2k1) z.scalar("k2k1", *k2k1);
  z.save(path);
}
std::string fmt_g(double x) {
  char b[32];
  std::snprintf(b, sizeof b, "%g", x);
  return b;
}
const ParamSet& set_of(const Mangsang& S, const std::string& n) {
  for (auto& p : S.sets)
    if (p.name == n) return p;
  throw std::runtime_error("unknown set " + n);
}

// ------------------------------------------------------------------ run
void run_all(size_t M) {
  Setup U(M);
  const auto& S = U.S;
  const size_t N = S.N, Y = NYEARS;
  const double eps2 = eps2_of(K2K1);
  auto MS = measures();
  auto tE = U.table(existing(S.L));
  std::vector<Table> tB;
  for (auto& m : MS) tB.push_back(U.table(existing(S.L) + m.st));
  Json meta = Json::object();
  meta["members"] = Json((long long)M);
  meta["build"] = Json(BUILD);
  meta["zone"] = Json(std::vector<double>{ZLO, ZHI});
  meta["tan_beta"] = Json(TAN_BETA);
  meta["k2k1"] = Json(K2K1);
  Json lab = Json::object(), lay = Json::object();
  for (auto& m : MS) { lab[m.key] = Json(m.label); lay[m.key] = layout_json(m.st); }
  meta["measures"] = lab;
  meta["existing"] = layout_json(existing(S.L));
  meta["layouts"] = lay;
  meta["stats"] = Json::object();
  {
    const auto& Ey = S.wy.Ey;
    std::vector<double> acc(N, 0.0);
    for (size_t w = 0; w < Ey.size(); ++w)
      for (size_t i = 0; i < N; ++i) {
        const double k = tE.K.v[w * N + i];
        acc[i] += Ey.v[w] * (k * k);
      }
    const double tot = pairwise_sum(Ey.data(), Ey.size());
    Json km = Json::array();
    for (size_t i = 0; i < N; ++i) km.push(Json(std::sqrt(acc[i] / tot)));
    meta["K_mean_existing"] = km;
  }
  const int ksw = BUILD - Y0;
  const auto x = np_linspace(-0.5, 0.5, N);
  std::vector<double> xx(N);
  for (size_t i = 0; i < N; ++i) xx[i] = x[i] * x[i];
  const double sxx = pairwise_sum(xx.data(), N);
  std::vector<char> inz(N);
  for (size_t i = 0; i < N; ++i) {
    const double z = (double(i) + 0.5) * S.dy;
    inz[i] = z >= ZLO && z <= ZHI;
  }
  for (auto& p : S.sets) {
    std::vector<double> bE(N, B_EQ);
    auto t0 = std::chrono::steady_clock::now();
    auto sp = U.run(tE, tE, U.ospin, Nd<double>({M, N}, 0.0), SPIN, p, bE, bE, eps2, false);
    const Nd<double> S300 = sp.Send;
    auto r = U.run(tE, tE, U.orec, S300, Y, p, bE, bE, eps2, true);
    auto ref = mean_lead_f32(r.smean.data(), M * Y, N);
    auto dmin = minus_ref(r.smin, ref), dmean = minus_ref(r.smean, ref);
    save_npz(OUT + "/" + p.name + "_existing.npz", packed(dmin), mean_members(dmean), &ref);
    Json st = Json::object();
    auto am = mean_last_f32(r.smean.data(), M * Y, N);
    st["sd_annual_mean"] = Json(double(std_f32(am.data(), am.size())));
    std::vector<double> rot(M * Y), tmp(N);
    for (size_t k = 0; k < M * Y; ++k) {
      for (size_t i = 0; i < N; ++i) tmp[i] = double(dmean.v[k * N + i]) * x[i];
      rot[k] = pairwise_sum(tmp.data(), N);
    }
    st["sd_rotation"] = Json(np_std(rot) / sxx);
    std::vector<float> ends;
    for (size_t k = 0; k < M * Y; ++k) { ends.push_back(dmin.v[k * N + 3]); ends.push_back(dmin.v[k * N + N - 4]); }
    st["median_annual_min_ends"] = Json(double(median_f32(ends)));
    st["ref_range"] = Json(std::vector<double>{*std::min_element(ref.begin(), ref.end()), *std::max_element(ref.begin(), ref.end())});
    meta["stats"][p.name + "|existing"] = st;
    std::printf("%-10s existing %.0f s | ref %.1f..%.1f | sd_annual_mean %.4f sd_rotation %.4f median_annual_min_ends %.4f\n",
                p.name.c_str(), secs(t0), st.at("ref_range")[0].num(), st.at("ref_range")[1].num(),
                st.at("sd_annual_mean").num(), st.at("sd_rotation").num(), st.at("median_annual_min_ends").num());
    std::fflush(stdout);
    auto xsE = xs_mean(S.wy.Ey, tE.K, p.a, B_EQ, p.ce, p.ca, DTF, 8);
    for (size_t k = 0; k < MS.size(); ++k) {
      auto xsB = xs_mean(S.wy.Ey, tB[k].K, p.a, B_EQ, p.ce, p.ca, DTF, 8);
      for (std::string var : {"mp", "full"}) {
        t0 = std::chrono::steady_clock::now();
        std::vector<double> bB = bE;
        if (var == "mp")
          for (size_t i = 0; i < N; ++i) bB[i] = bE[i] + p.a * (xsB[i] - xsE[i]);
        auto q = U.run(tE, tB[k], U.orec, S300, ksw, p, bE, bB, eps2, true);
        auto qmin = minus_ref(q.smin, ref);
        auto mean = mean_members(minus_ref(q.smean, ref));
        save_npz(OUT + "/" + p.name + "_" + MS[k].key + "_" + var + ".npz", packed(qmin), mean, nullptr);
        std::vector<double> dz;
        std::vector<float> m40, m100, out;
        for (size_t i = 0; i < N; ++i) {
          if (inz[i]) {
            dz.push_back(xsB[i] - xsE[i]);
            m40.push_back(mean(2040 - Y0, i));
            m100.push_back(mean(Y - 1, i));
          } else out.push_back(mean(Y - 1, i));
        }
        Json s = Json::object();
        s["xs_shift_zone"] = Json(np_mean(dz));
        s["mean_2040_zone"] = Json(double(mean_f32(m40.data(), m40.size())));
        s["mean_2100_zone"] = Json(double(mean_f32(m100.data(), m100.size())));
        s["mean_2100_zone_min"] = Json(double(*std::min_element(m100.begin(), m100.end())));
        s["mean_2100_zone_max"] = Json(double(*std::max_element(m100.begin(), m100.end())));
        s["mean_2100_outside_min"] = Json(double(*std::min_element(out.begin(), out.end())));
        s["mean_2100_all"] = Json(double(mean_f32(mean.row(Y - 1), N)));
        meta["stats"][p.name + "|" + MS[k].key + "|" + var] = s;
        std::printf("%-10s %-10s %-4s %.0f s |", p.name.c_str(), MS[k].key.c_str(), var.c_str(), secs(t0));
        for (auto& kv : s.items()) std::printf(" %s %.1f", kv.first.c_str(), kv.second.num());
        std::printf("\n");
        std::fflush(stdout);
      }
    }
    save_json(meta, OUT + "/meta.json", true);
  }
}

// ------------------------------------------------------------------ verify
void verify() {
  const size_t M = 40;
  Setup U(M);
  auto& S = U.S;
  const size_t N = S.N;
  const auto& p = S.sets[0];
  const double eps2 = eps2_of(K2K1);
  std::vector<double> b(N, B_EQ);
  auto K1 = U.table({});
  {  // V1
    auto r = U.run(K1, K1, U.order, Nd<double>({M, N}, 0.0), 1000000000, p, b, b, eps2, true);
    auto old = Nd<float>::from(load_npz(outdir() + "/ens_calibrated.npz").at("smin"));
    const size_t Y = NYEARS, ntot = SPIN + Y;
    std::vector<float> sm(M * Y * N);
    for (size_t m = 0; m < M; ++m)
      for (size_t y = 0; y < Y; ++y)
        for (size_t i = 0; i < N; ++i) sm[(m * Y + y) * N + i] = r.smean(m, SPIN + y, i);
    auto mu = mean_lead_f32(sm.data(), M * Y, N);
    std::vector<double> d(M * Y * N), dm(N, 0.0);
    for (size_t m = 0; m < M; ++m)
      for (size_t y = 0; y < Y; ++y)
        for (size_t i = 0; i < N; ++i) {
          const size_t k = (m * Y + y) * N + i;
          d[k] = double(float(r.smin(m, SPIN + y, i) - mu[i]) - old.v[k]);
          dm[i] += d[k];
        }
    (void)ntot;
    for (auto& x : dm) x /= double(M * Y);
    double mx = 0;
    for (size_t k = 0; k < d.size(); ++k) mx = std::max(mx, std::abs(d[k] - dm[k % N]));
    std::printf("V1 no structures vs ens_calibrated (first 40 members; the old reference used 500 members): max |diff - const| %.2e m, const sd over transects %.3f m\n",
                mx, np_std(dm));
  }
  {  // V2
    auto stc = existing(S.L) + detached(200.0, 200.0, 150.0, 0.3) + groynes(100.0, 400.0, 3000.0, 4500.0);
    auto K = U.table(stc);
    auto r = U.run(K, K, cols(Nd<int64_t>({4, U.order.dim(1)}, std::vector<int64_t>(U.order.v.begin(), U.order.v.begin() + 4 * U.order.dim(1))), 0, 20),
                   Nd<double>({4, N}, 0.0), 1000000000, p, b, b, eps2, true, 0, 0.0, 0.0);
    double mxm = 0, ptp = 0;
    for (size_t m = 0; m < 4; ++m) {
      std::vector<double> row(r.Send.row(m), r.Send.row(m) + N);
      mxm = std::max(mxm, std::abs(np_mean(row)));
      ptp += *std::max_element(row.begin(), row.end()) - *std::min_element(row.begin(), row.end());
    }
    std::printf("V2 sand conservation (20 years, cross-shore off): mean position %.2e m, range of the planform %.1f m\n", mxm, ptp / 4);
    // V3
    auto xs0 = xs_mean(S.wy.Ey, K1.K, p.a, B_EQ, p.ce, p.ca, DTF, 8), xs1 = xs_mean(S.wy.Ey, K.K, p.a, B_EQ, p.ce, p.ca, DTF, 8);
    std::vector<double> bb(N);
    for (size_t i = 0; i < N; ++i) bb[i] = b[i] + p.a * (xs1[i] - xs0[i]);
    const int nwy = S.wy.nwy;
    Nd<int64_t> od({1, size_t(8 * nwy)});
    for (int k = 0; k < 8 * nwy; ++k) od.v[k] = k % nwy;
    auto r3 = struct_ensemble(S.wy.Ey, S.wy.Py, K.K, K.K, od, Nd<double>({1, N}, 0.0), 1000000000, S.dy, DC, 0.0, p.a, bb, bb,
                              p.ce, p.ca, DTF, 0.0, {}, {}, {}, {}, TAN_BETA, true);
    double lo = HUGE_VAL, hi = -HUGE_VAL, mx = 0;
    for (size_t i = 0; i < N; ++i) {
      lo = std::min(lo, xs1[i] - xs0[i]);
      hi = std::max(hi, xs1[i] - xs0[i]);
      double s = 0;
      for (int y = 7 * nwy; y < 8 * nwy; ++y) s += r3.smean(0, y, i);
      mx = std::max(mx, std::abs(s / nwy - xs0[i]));
    }
    std::printf("V3 cross-shore shift by sheltering: %.1f..%.1f m; after the offset correction the mean differs from the unsheltered one by %.2e m\n", lo, hi, mx);
  }
  {  // V4
    std::vector<double> p50, p25;
    for (int g = 0; g < 2; ++g) {
      const double dy = g == 0 ? 50.0 : 25.0;
      const int n = g == 0 ? S.N : 2 * S.N;
      auto Kg = U.table(existing(S.L) + detached(200.0, 200.0, 150.0, 0.0), 0, n, dy);
      Kg.gf.clear();
      Kg.gl.clear();
      std::vector<double> bg(n, B_EQ);
      Nd<int64_t> o8({8, 30});
      for (size_t m = 0; m < 8; ++m)
        for (size_t y = 0; y < 30; ++y) o8(m, y) = U.order(m, y);
      auto r = U.run(Kg, Kg, o8, Nd<double>({8, size_t(n)}, 0.0), 1000000000, p, bg, bg, eps2, true, dy, 0.0, 0.0);
      std::vector<double> pr(n, 0.0);
      for (size_t m = 0; m < 8; ++m)
        for (size_t y = 25; y < 30; ++y)
          for (int i = 0; i < n; ++i) pr[i] += r.smean(m, y, i) / 40.0;
      if (g == 0) p50 = pr;
      else for (size_t i = 0; i < size_t(S.N); ++i) p25.push_back(0.5 * (pr[2 * i] + pr[2 * i + 1]));
    }
    double mx = 0, ss = 0;
    for (size_t i = 0; i < p50.size(); ++i) { mx = std::max(mx, std::abs(p50[i] - p25[i])); ss += (p50[i] - p25[i]) * (p50[i] - p25[i]); }
    std::printf("V4 grid 50 m vs 25 m (planform after 30 years, 50 m means): max diff %.2f m, rms %.2f m, planform range %.1f m\n", mx,
                std::sqrt(ss / p50.size()), *std::max_element(p50.begin(), p50.end()) - *std::min_element(p50.begin(), p50.end()));
  }
  auto kmean = [&](const Table& T) {
    const auto& Ey = S.wy.Ey;
    std::vector<double> acc(N, 0.0);
    for (size_t w = 0; w < Ey.size(); ++w)
      for (size_t i = 0; i < N; ++i) acc[i] += Ey.v[w] * double(T.K.v[w * N + i]) * double(T.K.v[w * N + i]);
    const double tot = pairwise_sum(Ey.data(), Ey.size());
    for (auto& a : acc) a = std::sqrt(a / tot);
    return acc;
  };
  {
    auto km = kmean(U.table(existing(S.L)));
    std::printf("energy-weighted K of the existing structures at s = 25, 275, 525, 1025, 2025, 2825, 4625, 5125, 5375, 5625: [");
    for (int i : {0, 5, 10, 20, 40, 56, 92, 102, 107, 112}) std::printf(" %.3f", km[i]);
    std::printf("]\n");
  }
  for (auto& m : measures()) {
    auto km = kmean(U.table(m.st));
    std::printf("%-10s n %zu | energy-weighted K at s = 125..675 step 50: [", m.key.c_str(), m.st.size());
    for (int i = 2; i < 14; ++i) std::printf(" %.2f", km[i]);
    std::printf("]\n");
  }
  for (double d : {3.0, 6.0, 13.2}) {
    const auto& th = S.tip_angle(d);
    const auto& Ey = S.wy.Ey;
    const auto& Py = S.wy.Py;
    double sw = 0, swt = 0, swp = 0;
    for (size_t k = 0; k < Ey.size(); ++k) {
      const double w = std::pow(Ey.v[k], 1.25);
      sw += w; swt += w * th.v[k]; swp += w * Py.v[k] * Py.v[k];
    }
    const double mu = swt / sw;
    double sv = 0;
    for (size_t k = 0; k < Ey.size(); ++k) sv += std::pow(Ey.v[k], 1.25) * (th.v[k] - mu) * (th.v[k] - mu);
    std::vector<double> tv(th.v);
    std::printf("tip angle at depth %.1f m: energy-weighted mean %.1f deg, sd %.1f, p1 %.0f p99 %.0f | breaker angle sd %.1f\n", d, mu,
                std::sqrt(sv / sw), quantile(tv, 0.01), quantile(tv, 0.99), degrees(std::sqrt(swp / sw)));
  }
}

// ------------------------------------------------------------------ extra
void extra(size_t M, const std::string& name) {
  Setup U(M);
  auto& S = U.S;
  const size_t N = S.N, Y = NYEARS;
  const auto& p = set_of(S, name);
  const int ksw = BUILD - Y0;
  std::vector<double> bE(N, B_EQ);
  auto tE = U.table(existing(S.L));
  auto xsE = xs_mean(S.wy.Ey, tE.K, p.a, B_EQ, p.ce, p.ca, DTF, 8);
  struct Case { std::string tag; double k2k1; int rule; Layout lay; };
  std::vector<Case> cases = {{"k2k1_0", 0.0, 0, detached(200.0, 200.0, 150.0, 0.0)},
                             {"k2k1_1", 1.0, 0, detached(200.0, 200.0, 150.0, 0.0)},
                             {"x100", K2K1, 0, detached(200.0, 200.0, 100.0, 0.0)},
                             {"x250", K2K1, 0, detached(200.0, 200.0, 250.0, 0.0)},
                             {"long", K2K1, 0, detached(300.0, 100.0, 150.0, 0.0)},
                             {"wholebeach", K2K1, 0, detached(200.0, 200.0, 150.0, 0.0, 150.0, 5500.0)}};
  std::map<double, std::pair<Nd<double>, std::vector<float>>> spun;
  for (auto& c : cases) {
    const double e2 = eps2_of(c.k2k1);
    if (!spun.count(c.k2k1)) {
      auto sp = U.run(tE, tE, U.ospin, Nd<double>({M, N}, 0.0), SPIN, p, bE, bE, e2, false);
      auto r = U.run(tE, tE, U.orec, sp.Send, Y, p, bE, bE, e2, true);
      auto ref = mean_lead_f32(r.smean.data(), M * Y, N);
      spun[c.k2k1] = {sp.Send, ref};
      save_npz(OUT + "/x_" + name + "_existing_k2k1_" + fmt_g(c.k2k1) + ".npz", packed(minus_ref(r.smin, ref)),
               mean_members(minus_ref(r.smean, ref)), &ref);
    }
    auto& [S300, ref] = spun[c.k2k1];
    auto tB = U.table(existing(S.L) + c.lay, c.rule);
    auto xsB = xs_mean(S.wy.Ey, tB.K, p.a, B_EQ, p.ce, p.ca, DTF, 8);
    std::vector<double> bB(N);
    for (size_t i = 0; i < N; ++i) bB[i] = bE[i] + p.a * (xsB[i] - xsE[i]);
    auto q = U.run(tE, tB, U.orec, S300, ksw, p, bE, bB, e2, true);
    save_npz(OUT + "/x_" + name + "_" + c.tag + ".npz", packed(minus_ref(q.smin, ref)), mean_members(minus_ref(q.smean, ref)),
             nullptr, &c.k2k1);
    std::printf("%s %s done\n", name.c_str(), c.tag.c_str());
    std::fflush(stdout);
  }
}

// ------------------------------------------------------------------ matched
void matched(size_t M) {
  const double MK2K1 = 1.0, MKT = 0.8;
  Setup U(M);
  auto& S = U.S;
  const size_t N = S.N, Y = NYEARS;
  const double e2 = eps2_of(MK2K1);
  const int ksw = BUILD - Y0;
  std::vector<std::pair<std::string, Layout>> lay = {{"detached", detached(200.0, 200.0, 150.0, 0.0)},
                                                     {"submerged06", detached(200.0, 200.0, 150.0, 0.6)},
                                                     {"submerged", detached(200.0, 200.0, 150.0, MKT)},
                                                     {"reef", detached(300.0, 100.0, 150.0, MKT)},
                                                     {"groynes", groynes(100.0, 400.0)},
                                                     {"groynes200", groynes(200.0, 600.0)}};
  auto tE = U.table(existing(S.L));
  std::vector<Table> tB;
  for (auto& [k, l] : lay) tB.push_back(U.table(existing(S.L) + l));
  Json stats = Json::object();
  for (auto& p : S.sets) {
    std::vector<double> bE(N, B_EQ);
    auto sp = U.run(tE, tE, U.ospin, Nd<double>({M, N}, 0.0), SPIN, p, bE, bE, e2, false);
    auto r = U.run(tE, tE, U.orec, sp.Send, Y, p, bE, bE, e2, true);
    auto ref = mean_lead_f32(r.smean.data(), M * Y, N);
    auto m0 = mean_members(minus_ref(r.smean, ref));
    save_npz(OUT + "/m_" + p.name + "_existing.npz", packed(minus_ref(r.smin, ref)), m0, &ref);
    auto xsE = xs_mean(S.wy.Ey, tE.K, p.a, B_EQ, p.ce, p.ca, DTF, 8);
    for (size_t k = 0; k < lay.size(); ++k) {
      auto xsB = xs_mean(S.wy.Ey, tB[k].K, p.a, B_EQ, p.ce, p.ca, DTF, 8);
      std::vector<double> bB(N);
      for (size_t i = 0; i < N; ++i) bB[i] = bE[i] + p.a * (xsB[i] - xsE[i]);
      auto q = U.run(tE, tB[k], U.orec, sp.Send, ksw, p, bE, bB, e2, true);
      auto mean = mean_members(minus_ref(q.smean, ref));
      save_npz(OUT + "/m_" + p.name + "_" + lay[k].first + ".npz", packed(minus_ref(q.smin, ref)), mean, nullptr);
      std::vector<float> d(N);
      for (size_t i = 0; i < N; ++i) d[i] = mean(Y - 1, i) - m0(Y - 1, i);
      const float dmax = *std::max_element(d.begin(), d.end()), dmin = *std::min_element(d.begin(), d.end());
      const float dm = mean_f32(d.data(), N);
      Json s = Json::object();
      s["advance_max"] = Json(double(dmax));
      s["retreat_max"] = Json(double(dmin));
      s["mean_all"] = Json(double(dm));
      stats[p.name + "|" + lay[k].first] = s;
      std::printf("%-10s %-11s planform change in 2100: max %+5.1f min %+5.1f mean %+5.2f m\n", p.name.c_str(), lay[k].first.c_str(),
                  dmax, dmin, dm);
      std::fflush(stdout);
    }
  }
  Json meta = Json::object();
  meta["k2k1"] = Json(MK2K1);
  meta["kt"] = Json(MKT);
  meta["members"] = Json((long long)M);
  Json lj = Json::object();
  for (auto& [k, l] : lay) lj[k] = layout_json(l);
  meta["layouts"] = lj;
  meta["stats"] = stats;
  save_json(meta, OUT + "/meta_matched.json", true);
}
}  // namespace

int main(int argc, char** argv) {
  ensure_dir(OUT);
  const std::string mode = argc > 1 ? argv[1] : "run";
  auto t0 = std::chrono::steady_clock::now();
  if (mode == "verify") verify();
  else if (mode == "matched") matched(argc > 2 ? std::stoul(argv[2]) : 500);
  else if (mode == "extra") extra(argc > 2 ? std::stoul(argv[2]) : 500, argc > 3 ? argv[3] : "calibrated");
  else run_all(argc > 2 ? std::stoul(argv[2]) : 500);
  std::printf("total %.0f s\n", secs(t0));
}

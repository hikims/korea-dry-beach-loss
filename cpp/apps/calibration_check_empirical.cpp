// Feasibility check (port of calibration/check_empirical.py, mangsang only): can the Sentinel-2 waterlines test the
// intermediate quantities of the first-loss theory (fluctuation variance, recovery time, down-crossing rate of
// shallow levels)? See the Python docstring for the method; signals A (alongshore mean), R (rotation), NW (mean of the
// north-west 1.8 km), NWr = NW - A, corrected for the wave set-up at image time.
//   calibration_check_empirical [--site mangsang]      -> <out>/empirical_check.json
// The synthetic error records use numpy's default_rng(20261208).standard_normal stream in the same order as the
// Python script (bit for bit), and e = z @ Lc.T with the fused multiply-adds of OpenBLAS; the records of one
// simulation set are processed in parallel (TBB).
#include <tbb/parallel_for.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <string>

#include "coast/calibration/common.hpp"
#include "coast/calibration/site.hpp"
#include "coast/linalg.hpp"
#include "coast/stats.hpp"

using namespace coast;
using namespace coast::cal;

namespace {

using Vec = std::vector<double>;
const double NaN = std::nan("");
const char* const SIG_KEYS[4] = {"A", "R", "NW", "NWr"};
const double LEVELS[5] = {3.0, 5.0, 8.0, 10.0, 15.0};
const double BINS[11][2] = {{0, 5.5},     {5.5, 15},   {15, 45},   {45, 120},   {120, 240},  {240, 300},
                            {300, 430}, {430, 640}, {640, 800}, {800, 1500}, {1500, 4000}};

std::string pystr(double L) {  // str() of a float such as 3.0
  char b[32];
  std::snprintf(b, sizeof b, "%.1f", L);
  return b;
}

struct Ctx {
  const Site& S;
  size_t nt;
  int N;
  Mat2 WA, WR, WN;
  std::vector<uint8_t> good, OK;
  Vec off, tday;
  std::vector<int> I, J;
  Vec LAG;
  std::vector<std::vector<size_t>> BIN;
  explicit Ctx(const Site& s) : S(s), nt(s.nt()), N(s.N) {}

  // A, R, NW of a field at the scene times
  std::array<Vec, 3> signals(const Mat2& X) const {
    std::array<Vec, 3> o{Vec(nt), Vec(nt), Vec(nt)};
    Vec za(N), zr(N), zn(N);
    for (size_t k = 0; k < nt; ++k) {
      for (int j = 0; j < N; ++j) {
        const double z = OK[k * N + j] ? X(k, j) - off[j] : 0.0;
        za[j] = WA(k, j) * z;
        zr[j] = WR(k, j) * z;
        zn[j] = WN(k, j) * z;
      }
      o[0][k] = np_sum(za);
      o[1][k] = np_sum(zr);
      o[2][k] = np_sum(zn);
    }
    return o;
  }
  std::pair<Vec, double> setup_out(const Vec& x) const {
    const Vec& w = S.w;
    std::vector<uint8_t> m(nt);
    for (size_t i = 0; i < nt; ++i) m[i] = good[i] && std::isfinite(x[i]);
    const double wm = np_mean(select(w, m)), xm = np_mean(select(x, m));
    Vec wc(nt);
    for (size_t i = 0; i < nt; ++i) wc[i] = w[i] - wm;
    Vec a, b;
    for (size_t i = 0; i < nt; ++i)
      if (m[i]) {
        a.push_back(wc[i] * (x[i] - xm));
        b.push_back(wc[i] * wc[i]);
      }
    const double g = np_sum(a) / np_sum(b);
    Vec r(nt);
    for (size_t i = 0; i < nt; ++i) r[i] = x[i] - g * wc[i] - xm;
    return {r, g};
  }
  std::pair<std::array<Vec, 4>, std::array<double, 2>> package(const Vec& A, const Vec& R, const Vec& NW) const {
    auto [A2, gA] = setup_out(A);
    auto [NW2, gN] = setup_out(NW);
    Vec NWr(nt);
    for (size_t i = 0; i < nt; ++i) NWr[i] = NW[i] - A[i];
    const double mr = median(select(R, good)), mn = median(select(NWr, good));
    Vec R2(nt), NWr2(nt);
    for (size_t i = 0; i < nt; ++i) {
      R2[i] = R[i] - mr;
      NWr2[i] = NWr[i] - mn;
    }
    return {{A2, R2, NW2, NWr2}, {gA, gN}};
  }
  Vec variogram(const Vec& x) const {
    Vec g(BIN.size());
    for (size_t b = 0; b < BIN.size(); ++b) {
      if (BIN[b].empty()) { g[b] = NaN; continue; }
      Vec d(BIN[b].size());
      for (size_t q = 0; q < d.size(); ++q) {
        const size_t p = BIN[b][q];
        const double dd = x[J[p]] - x[I[p]];
        d[q] = 0.5 * (dd * dd);
      }
      g[b] = np_mean(d);
    }
    return g;
  }
  Json fit_time(const Vec& g, const Vec& npairs) const {
    const size_t nb = BIN.size();
    Vec lag(nb), w(nb);
    for (size_t b = 0; b < nb; ++b) {
      Vec l(BIN[b].size());
      for (size_t q = 0; q < l.size(); ++q) l[q] = LAG[BIN[b][q]];
      lag[b] = np_mean(l);
      w[b] = std::sqrt(npairs[b]);
    }
    auto Tgrid = logspace(std::log10(3.0), std::log10(3000.0), 400);
    Tgrid.front() = 3.0;
    Tgrid.back() = 3000.0;
    auto err = [&](double T, double& s) {
      Vec f(nb), a(nb), c(nb), e(nb);
      for (size_t b = 0; b < nb; ++b) {
        f[b] = 1.0 - std::exp(-lag[b] / T);
        a[b] = (w[b] * f[b]) * (g[b] - g[0]);
        c[b] = (w[b] * f[b]) * f[b];
      }
      s = std::max(np_sum(a) / np_sum(c), 0.0);
      for (size_t b = 0; b < nb; ++b) {
        const double r = (g[b] - g[0]) - s * f[b];
        e[b] = w[b] * (r * r);
      }
      return np_sum(e);
    };
    double be = 0, bT = 0, bs = 0;
    bool have = false;
    for (double T : Tgrid) {
      double s;
      const double e = err(T, s);
      if (!have || e < be) { be = e; bT = T; bs = s; have = true; }
    }
    double tmin = HUGE_VAL, tmax = -HUGE_VAL;
    for (double T : Tgrid) {
      double s;
      if (err(T, s) <= 1.25 * be + 1e-12) { tmin = std::min(tmin, T); tmax = std::max(tmax, T); }
    }
    Json j = Json::object();
    j["T_days"] = bT;
    j["slow_var"] = bs;
    j["T_range_days"] = floats({tmin, tmax});
    return j;
  }
  std::array<int, 5> crossings(const Vec& x) const {
    Vec y = select(x, good);
    std::array<int, 5> c{};
    for (int l = 0; l < 5; ++l)
      for (size_t i = 0; i + 1 < y.size(); ++i) c[l] += (y[i] >= -LEVELS[l]) && (y[i + 1] < -LEVELS[l]);
    return c;
  }
};

Json ints(const std::array<int, 5>& c) {
  Json j = Json::array();
  for (int x : c) j.push(Json(x));
  return j;
}

}  // namespace

int main(int argc, char** argv) {
  SiteCfg cfg = site_from_args(argc, argv);
  if (cfg.key != "mangsang") {
    std::fprintf(stderr, "set COAST_SITE=mangsang\n");
    return 1;
  }
  const double t_start = wall_seconds();
  const Site S(cfg);
  Ctx C(S);
  const size_t nt = S.nt();
  const int N = S.N;
  Pcg64 rng(20261208);
  C.OK.resize(nt * N);
  for (size_t q = 0; q < nt * N; ++q) C.OK[q] = std::isfinite(S.obs.v[q]);
  Vec sc(N);
  const double smean = np_mean(S.s);
  for (int j = 0; j < N; ++j) sc[j] = (S.s[j] - smean) / S.L;
  std::vector<uint8_t> NWSEC(N);
  for (int j = 0; j < N; ++j) NWSEC[j] = S.s[j] < 1800.0;
  {  // np.nanmean(obs, axis=0), non-finite -> 0
    Vec tot(N, 0.0), cnt(N, 0.0);
    for (size_t i = 0; i < nt; ++i)
      for (int j = 0; j < N; ++j) {
        const double v = S.obs(i, j);
        tot[j] = i == 0 ? (std::isnan(v) ? 0.0 : v) : tot[j] + (std::isnan(v) ? 0.0 : v);
        cnt[j] += std::isnan(v) ? 0 : 1;
      }
    C.off.resize(N);
    for (int j = 0; j < N; ++j) {
      C.off[j] = tot[j] / cnt[j];
      if (!std::isfinite(C.off[j])) C.off[j] = 0.0;
    }
  }
  C.tday.resize(nt);
  for (size_t i = 0; i < nt; ++i) C.tday[i] = double(S.t[i] - S.t[0]) / 24.0;
  const double years = C.tday.back() / 365.25;

  // signals as linear weights on the field
  C.WA = Mat2({nt, (size_t)N}, 0.0);
  C.WR = Mat2({nt, (size_t)N}, 0.0);
  C.WN = Mat2({nt, (size_t)N}, 0.0);
  C.good.assign(nt, 0);
  for (size_t k = 0; k < nt; ++k) {
    std::vector<int> m;
    int nnw = 0;
    for (int j = 0; j < N; ++j)
      if (C.OK[k * N + j]) {
        m.push_back(j);
        nnw += NWSEC[j];
      }
    if (m.size() < 20 || nnw < 12) continue;
    // pinv([sc, 1]) = (A^T A)^-1 A^T
    double s11 = 0, s1 = 0, n = double(m.size());
    for (int j : m) { s11 += sc[j] * sc[j]; s1 += sc[j]; }
    const double det = s11 * n - s1 * s1;
    for (int j : m) {
      C.WR(k, j) = (n * sc[j] - s1) / det;
      C.WA(k, j) = (s11 - s1 * sc[j]) / det;
      if (NWSEC[j]) C.WN(k, j) = 1.0 / nnw;
    }
    C.good[k] = 1;
  }
  for (size_t i = 0; i < nt; ++i)
    for (size_t j = i + 1; j < nt; ++j)
      if (C.good[i] && C.good[j]) {
        C.I.push_back((int)i);
        C.J.push_back((int)j);
        C.LAG.push_back(C.tday[j] - C.tday[i]);
      }
  for (auto& b : BINS) {
    std::vector<size_t> v;
    for (size_t p = 0; p < C.LAG.size(); ++p)
      if (C.LAG[p] > b[0] && C.LAG[p] <= b[1]) v.push_back(p);
    C.BIN.push_back(v);
  }
  Vec npairs;
  for (auto& b : C.BIN) npairs.push_back(double(b.size()));
  const size_t ngood = count(C.good);

  Json res = Json::object();
  res["scenes"] = (long long)ngood;
  res["record_years"] = years;
  {
    Json bins = Json::array();
    for (auto& b : BINS) {
      Json p = Json::array();
      for (double x : b) p.push(x == std::floor(x) ? Json((long long)x) : Json(x));
      bins.push(p);
    }
    res["lag_bins_days"] = bins;
  }
  {
    Json p = Json::array();
    for (double x : npairs) p.push(Json((long long)x));
    res["pairs_per_bin"] = p;
  }
  res["levels_m"] = floats(Vec(LEVELS, LEVELS + 5));
  res["nw_section_transects"] = (long long)count(NWSEC);

  // ---------------------------------------------------------------- 1. observations
  Mat2 Xo({nt, (size_t)N});
  for (size_t q = 0; q < nt * N; ++q) Xo.v[q] = C.OK[q] ? S.obs.v[q] : 0.0;
  auto so = C.signals(Xo);
  auto [obs_sig, reg] = C.package(so[0], so[1], so[2]);
  Json observed = Json::object();
  {
    Json r = Json::object();
    r["setup_A"] = reg[0];
    r["setup_NW"] = reg[1];
    observed["setup_coefficients"] = r;
  }
  std::printf("scenes %zu, record %.1f yr, pairs within 5.5 d: %.0f\n", ngood, years, npairs[0]);
  for (int k = 0; k < 4; ++k) {
    const Vec& x = obs_sig[k];
    Vec g = C.variogram(x);
    Json ft = C.fit_time(g, npairs);
    Vec xg = select(x, C.good);
    const double tot = np_var(xg.data(), xg.size());
    Json j = Json::object();
    j["total_var"] = tot;
    j["pair_var"] = g[0];
    j["variogram"] = floats(g);
    j["fit"] = ft;
    j["crossings"] = ints(C.crossings(x));
    observed[SIG_KEYS[k]] = j;
    std::printf("  observed %-4s total sd %6.2f  pair sd %6.2f  time %5.0f d\n", SIG_KEYS[k], std::sqrt(tot), std::sqrt(g[0]),
                ft.at("T_days").num());
  }
  res["observed"] = observed;

  // covariance of the scene-level error of (A, R, NW) from the close pairs
  const auto& b0 = C.BIN[0];
  Mat2 D({b0.size(), 3});
  const int dk[3] = {0, 1, 2};
  for (size_t q = 0; q < b0.size(); ++q)
    for (int c = 0; c < 3; ++c) D(q, c) = obs_sig[dk[c]][C.J[b0[q]]] - obs_sig[dk[c]][C.I[b0[q]]];
  Mat CERR(3, 3);
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) {
      double s = 0.0;
      for (size_t q = 0; q < b0.size(); ++q) s = std::fma(D(q, a), D(q, b), s);
      CERR(a, b) = 0.5 * s / double(b0.size());
    }
  {
    Json ce = Json::array();
    for (int a = 0; a < 3; ++a) {
      Json r = Json::array();
      for (int b = 0; b < 3; ++b) r.push(CERR(a, b));
      ce.push(r);
    }
    res["error_cov_A_R_NW"] = ce;
  }
  std::printf("error sd from close pairs: A %.2f  R %.2f  NW %.2f m\n", std::sqrt(CERR(0, 0)), std::sqrt(CERR(1, 1)),
              std::sqrt(CERR(2, 2)));

  // ---------------------------------------------------------------- 2. model
  Json cb = Json::load(cfg.path(cfg.out + "/calibration_base.json"));
  const Json& th_fit = cb.at("theta");
  const std::vector<std::pair<std::string, Vec>> PAR{
      {"fitted", {th_fit.at("a").num(), th_fit.at("c_ero").num(), th_fit.at("c_acc").num(), th_fit.at("kappa").num()}},
      {"idealised", {-0.009, -0.2, -0.13, 5000.0}}};
  const double g_setup = (reg[0] + reg[1]) / 2.0;
  std::map<std::string, Mat2> MOD;
  struct Full { Vec A, NW; int i0, i1; };
  std::map<std::string, Full> FULL;

  auto at_scenes = [&](const Mat2& full) {  // St = full[idx] - mean over good scenes
    Mat2 St({nt, (size_t)N});
    const int64_t nr = (int64_t)full.dim(0);
    for (size_t i = 0; i < nt; ++i) {
      const int64_t k = std::clamp<int64_t>(S.idx[i], 0, nr - 1);
      std::copy(full.row(k), full.row(k) + N, St.row(i));
    }
    Vec m(N, 0.0);
    bool first = true;
    for (size_t i = 0; i < nt; ++i) {
      if (!C.good[i]) continue;
      for (int j = 0; j < N; ++j) m[j] = first ? St(i, j) : m[j] + St(i, j);
      first = false;
    }
    for (int j = 0; j < N; ++j) m[j] /= double(ngood);
    for (size_t i = 0; i < nt; ++i)
      for (int j = 0; j < N; ++j) St(i, j) -= m[j];
    return St;
  };
  auto plus_off = [&](const Mat2& St) {
    Mat2 X = St;
    for (size_t i = 0; i < nt; ++i)
      for (int j = 0; j < N; ++j) X(i, j) = St(i, j) + C.off[j];
    return X;
  };
  std::vector<Mat2> fulls(PAR.size());
  tbb::parallel_for(size_t(0), PAR.size(), [&](size_t p) { fulls[p] = S.run(S.theta(PAR[p].second), std::nullopt, true); });
  for (size_t p = 0; p < PAR.size(); ++p) {
    const auto& [name, x] = PAR[p];
    const Mat2& full = fulls[p];
    Mat2 St = at_scenes(full);
    MOD[name] = St;
    auto ss = C.signals(plus_off(St));
    auto [sig, rg] = C.package(ss[0], ss[1], ss[2]);
    Json r = Json::object();
    r["theta"] = floats(x);
    for (int k = 0; k < 4; ++k) {
      Vec g = C.variogram(sig[k]);
      Json ft = C.fit_time(g, npairs);
      Vec vg = select(sig[k], C.good);
      Json j = Json::object();
      j["total_var"] = np_var(vg.data(), vg.size());
      j["pair_var"] = g[0];
      j["variogram"] = floats(g);
      j["fit"] = ft;
      r[SIG_KEYS[k]] = j;
      std::printf("  %-9s %-4s total sd %6.2f  pair sd %6.2f  time %5.0f d\n", name.c_str(), SIG_KEYS[k],
                  std::sqrt(j.at("total_var").num()), std::sqrt(g[0]), ft.at("T_days").num());
    }
    res[name] = r;
    Full F;
    int i0 = -1, i1 = -1;
    for (size_t i = 0; i < nt; ++i)
      if (C.good[i]) {
        if (i0 < 0) i0 = (int)S.idx[i];
        i1 = (int)S.idx[i];
      }
    F.i0 = i0;
    F.i1 = i1;
    const size_t nr = full.dim(0);
    F.A.resize(nr);
    F.NW.resize(nr);
    for (size_t r2 = 0; r2 < nr; ++r2) {
      Vec a(full.row(r2) + EDGE, full.row(r2) + N - EDGE), b;
      for (int j = 0; j < N; ++j)
        if (NWSEC[j] && j >= EDGE) b.push_back(full(r2, j));
      F.A[r2] = np_mean(a);
      F.NW[r2] = np_mean(b);
    }
    FULL[name] = F;
  }

  // ---------------------------------------------------------------- 3. crossings: observed against simulations
  Mat Lc;
  if (!cholesky(CERR, Lc)) throw std::runtime_error("error covariance not positive definite");
  Vec wcg(nt);
  {
    const double wm = np_mean(select(S.w, C.good));
    for (size_t i = 0; i < nt; ++i) wcg[i] = S.w[i] - wm;
  }
  using Counts = std::array<std::vector<std::array<int, 5>>, 4>;  // [signal][sim] -> counts per level
  auto simulate = [&](const Mat2* St, int nsim) {
    std::array<Vec, 3> s0;
    if (St) s0 = C.signals(plus_off(*St));
    else s0 = {Vec(nt, 0.0), Vec(nt, 0.0), Vec(nt, 0.0)};
    Vec z((size_t)nsim * nt * 3);  // the whole stream of this call, in numpy's order
    for (auto& v : z) v = np_standard_normal(rng);
    Counts out;
    for (auto& o : out) o.resize(nsim);
    tbb::parallel_for(0, nsim, [&](int q) {
      const double* zq = &z[(size_t)q * nt * 3];
      Vec A(nt), R(nt), NW(nt);
      for (size_t i = 0; i < nt; ++i) {
        double e[3];
        for (int j = 0; j < 3; ++j) {  // (z @ Lc.T)[i, j]
          double acc = zq[3 * i] * Lc(j, 0);
          acc = std::fma(zq[3 * i + 1], Lc(j, 1), acc);
          acc = std::fma(zq[3 * i + 2], Lc(j, 2), acc);
          e[j] = acc;
        }
        A[i] = (s0[0][i] + g_setup * wcg[i]) + e[0];
        R[i] = s0[1][i] + e[1];
        NW[i] = (s0[2][i] + g_setup * wcg[i]) + e[2];
      }
      auto [sig, rg] = C.package(A, R, NW);
      for (int k = 0; k < 4; ++k) out[k][q] = C.crossings(sig[k]);
    });
    return out;
  };
  auto column = [](const std::vector<std::array<int, 5>>& c, int j) {
    Vec v(c.size());
    for (size_t q = 0; q < c.size(); ++q) v[q] = c[q][j];
    return v;
  };
  const int NSIM = 4000;
  const std::vector<std::string> SIMN{"error_only", "fitted", "idealised"};
  std::map<std::string, Counts> SIM;
  SIM["error_only"] = simulate(nullptr, NSIM);
  SIM["fitted"] = simulate(&MOD["fitted"], NSIM);
  SIM["idealised"] = simulate(&MOD["idealised"], NSIM);
  Json ct = Json::object();
  const int korder[4] = {2, 3, 0, 1};  // NW, NWr, A, R
  for (int k : korder) {
    Json kj = Json::object();
    auto oc = C.crossings(obs_sig[k]);
    for (int j = 0; j < 5; ++j) {
      Json row = Json::object();
      row["observed"] = oc[j];
      for (auto& nm : SIMN) {
        Vec c = column(SIM[nm][k], j);
        Vec lo(c.size()), hi(c.size());
        for (size_t q = 0; q < c.size(); ++q) { lo[q] = c[q] < oc[j]; hi[q] = c[q] > oc[j]; }
        Json d = Json::object();
        d["mean"] = np_mean(c);
        d["sd"] = np_std(c);
        d["p05"] = quantile(c, 0.05);
        d["p95"] = quantile(c, 0.95);
        d["share_below_observed"] = np_mean(lo);
        d["share_above_observed"] = np_mean(hi);
        row[nm] = d;
      }
      for (const char* nm : {"fitted", "idealised"}) {
        Vec a = column(SIM["error_only"][k], j), b = column(SIM[nm][k], j);
        const double va = np_var(a.data(), a.size()), vb = np_var(b.data(), b.size());
        row[std::string("separation_") + nm] = (np_mean(b) - np_mean(a)) / std::sqrt(0.5 * (va + vb) + 1e-12);
      }
      std::printf("  %-4s %4.0f m: observed %3d | error only %5.1f | fitted %5.1f | idealised %5.1f\n", SIG_KEYS[k],
                  LEVELS[j], oc[j], row.at("error_only").at("mean").num(), row.at("fitted").at("mean").num(),
                  row.at("idealised").at("mean").num());
      kj[pystr(LEVELS[j])] = row;
    }
    ct[SIG_KEYS[k]] = kj;
  }
  res["crossing_test"] = ct;

  // ---------------------------------------------------------------- 4. what the scene times can see of the model's crossings
  Json samp = Json::object();
  for (auto& [name, x_] : PAR) {
    const Full& f = FULL[name];
    Vec x(f.NW.begin() + f.i0, f.NW.begin() + f.i1 + 1);
    const double md = median(x);
    for (auto& v : x) v -= md;
    Vec xs;
    for (size_t i = 0; i < nt; ++i)
      if (C.good[i]) xs.push_back(f.NW[std::clamp<int64_t>(S.idx[i], 0, (int64_t)f.NW.size() - 1)] - md);
    Json row = Json::object();
    for (double L : LEVELS) {
      int n6 = 0, ns = 0;
      for (size_t i = 0; i + 1 < x.size(); ++i) n6 += (x[i] >= -L) && (x[i + 1] < -L);
      for (size_t i = 0; i + 1 < xs.size(); ++i) ns += (xs[i] >= -L) && (xs[i + 1] < -L);
      Json c = Json::object();
      c["six_hourly"] = n6;
      c["at_scene_times"] = ns;
      row[pystr(L)] = c;
    }
    Json s = Json::object();
    s["sd_6h"] = np_std(x);
    s["min_6h"] = *std::min_element(x.begin(), x.end());
    s["counts"] = row;
    samp[name] = s;
  }
  res["sampling"] = samp;
  {
    Vec tg = select(C.tday, C.good), gaps(tg.size() - 1);
    for (size_t i = 0; i + 1 < tg.size(); ++i) gaps[i] = tg[i + 1] - tg[i];
    Json g = Json::object();
    g["median"] = median(gaps);
    g["p90"] = quantile(gaps, 0.9);
    g["max"] = *std::max_element(gaps.begin(), gaps.end());
    res["scene_gaps_days"] = g;
  }

  // ---------------------------------------------------------------- 5. one free parameter: can kappa alone match the rotation?
  const int NSIM2 = 1000;
  struct KRun { std::string cross; Vec x; Mat2 full; };
  std::vector<KRun> kr;
  for (auto& [cross, src] : {std::pair<std::string, Vec>{"weak", PAR[0].second}, std::pair<std::string, Vec>{"idealised", PAR[1].second}})
    for (double kap : {470.0, 1000.0, 1700.0, 3000.0, 5000.0, 9000.0}) kr.push_back({cross, {src[0], src[1], src[2], kap}, {}});
  tbb::parallel_for(size_t(0), kr.size(), [&](size_t i) { kr[i].full = S.run(S.theta(kr[i].x), std::nullopt, true); });
  Json kscan = Json::array();
  for (auto& k : kr) {
    Mat2 St = at_scenes(k.full);
    auto ss = C.signals(plus_off(St));
    auto [sig, rg] = C.package(ss[0], ss[1], ss[2]);
    Vec g = C.variogram(sig[1]);
    Json ft = C.fit_time(g, npairs);
    Counts sim = simulate(&St, NSIM2);
    const double kap = k.x[3];
    Json row = Json::object();
    row["cross_shore"] = k.cross;
    row["kappa"] = kap;
    row["K_cerc"] = kap * std::pow(th_fit.at("kappa").num(), -1.0) * 0.0181916949386061;
    Vec rg_ = select(sig[1], C.good), ng = select(sig[3], C.good);
    row["R_sd"] = np_std(rg_);
    row["R_time_days"] = ft.at("T_days");
    row["R_time_range"] = ft.at("T_range_days");
    row["NWr_sd"] = np_std(ng);
    for (auto [key, si] : {std::pair<const char*, int>{"R_crossings", 1}, std::pair<const char*, int>{"NWr_crossings", 3}}) {
      Json cj = Json::object();
      for (int j = 0; j < 5; ++j) {
        Vec c = column(sim[si], j);
        cj[pystr(LEVELS[j])] = floats({np_mean(c), quantile(c, 0.05), quantile(c, 0.95)});
      }
      row[key] = cj;
    }
    std::printf("  %-9s kappa %6.0f (K %.3f)  R sd %5.2f | time %5.0f d\n", k.cross.c_str(), kap, row.at("K_cerc").num(),
                row.at("R_sd").num(), ft.at("T_days").num());
    kscan.push(row);
  }
  res["kappa_scan"] = kscan;
  res.save(cfg.path(cfg.out + "/empirical_check.json"));
  std::printf("seconds %.1f\n", wall_seconds() - t_start);
  return 0;
}

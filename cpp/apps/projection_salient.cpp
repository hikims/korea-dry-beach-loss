// Shoreline model with the measured layouts of existing shore-parallel structures (port of
// projection/salient_model.py) and the model/statistics part of projection/salient_compare.py.
//   projection_salient compare   measured waterline (out/salient_obs.npz, salient_obs.json, salient_structures.json,
//                                written by salient_measure.py) against the model
//                                -> out/salient_compare.json, out/salient_profiles.npz
//   projection_salient model     sensitivity runs of every site (closures, transmission, variants)
//                                -> out/salient_model.npz (+ printed table, the former out/salient_model.log)
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <set>

#include <tbb/parallel_for.h>

#include "coast/projection/common.hpp"
#include "coast/projection/structures.hpp"

using namespace coast;
using namespace coast::proj;

namespace {
constexpr double DY = 25.0;
const std::vector<int> YEARS = {2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026};
const std::map<std::string, ParamSet> PSETS = {
    {"calibrated", {"calibrated", -0.0013390791900338276, -0.07785850730415425, -0.028061776045302952, 468.98189551726523}},
    {"idealised", {"idealised", -0.009, -0.2, -0.13, 5000.0}}};

// ------------------------------------------------------------------ forcing of a beach (salient_model.Forcing)
struct SiteForcing {
  double az = 0, delta = 0;
  std::string csv;
  WaveRecord rec;
  ModelForcing f;
  WaveYears wy;
  std::map<double, Nd<double>> th;
  std::mutex mu;
  void init(double lat, double az_) {
    az = az_;
    std::vector<std::string> waves;
    for (auto& e : std::filesystem::directory_iterator(pdir() + "/data/waves")) {
      const std::string nm = e.path().filename().string();
      if (nm.rfind("era5_", 0) == 0 && nm.substr(nm.size() - 4) == ".csv") waves.push_back(e.path().string());
    }
    std::sort(waves.begin(), waves.end());
    size_t wi = 0;
    double bd = HUGE_VAL;
    for (size_t k = 0; k < waves.size(); ++k) {
      const std::string b = std::filesystem::path(waves[k]).filename().string();
      const size_t a = b.find('_'), c = b.find('_', a + 1);
      const double d = std::abs(std::stod(b.substr(a + 1, c - a - 1)) - lat);
      if (d < bd) { bd = d; wi = k; }
    }
    csv = waves[wi];
    rec = read_wave_csv(csv);
    f = load_forcing(rec, az, DTF);
    delta = zero_drift(f.E, f.phi, 30.0, 601, 1);
    wy = cut_years(f, delta);
  }
  const Nd<double>& tip(double depth) {
    std::lock_guard<std::mutex> lk(mu);
    auto it = th.find(depth);
    if (it != th.end()) return it->second;
    auto t = depth_angle_series(rec, az, depth, degrees(delta));
    Nd<double> o({size_t(wy.nwy), size_t(STEPS)});
    for (size_t k = 0; k < o.v.size(); ++k) o.v[k] = t[wy.i0 + k];
    return th[depth] = std::move(o);
  }
  Table table(const Layout& st, int N) {
    return make_table(st, wy.Ey, wy.Py, [&](double d) -> const Nd<double>& { return tip(d); }, N, DY, 0);
  }
};

struct Q {  // structure of salient_structures.json
  std::string kind;
  double s1, s2, X;
};
Layout layout(const std::vector<Q>& st, double kt_sub = 0.6, double kt_em = 0.0) {
  Layout l;
  for (auto& q : st) l.push_back({2, q.s1, q.s2, q.X, q.kind == "sub" ? kt_sub : kt_em});
  return l;
}

struct Effect {
  Nd<double> d;            // (nwy, N) annual-mean change
  std::vector<double> xs;  // cross-shore shift xsB - xsA
  std::vector<double> K;   // energy-weighted sheltering of the full layout
};
// salient_model.effect
Effect effect(SiteForcing& F, int N, const Layout& pre, const Layout& all, const std::string& pset, const std::string& var,
              double k2k1 = 0.5) {
  const auto& p = PSETS.at(pset);
  const double eps2 = eps2_of(k2k1);
  auto K0 = F.table({}, N);
  Table KA = pre.empty() ? K0 : F.table(pre, N);
  Table KB = F.table(all, N);
  KA.gf.clear(); KA.gl.clear(); KB.gf.clear(); KB.gl.clear();
  const auto& Ey = F.wy.Ey;
  const int nwy = F.wy.nwy;
  std::vector<double> b0(N, B_EQ);
  auto xs0 = xs_mean(Ey, K0.K, p.a, B_EQ, p.ce, p.ca, DTF, 6);
  auto xsA = pre.empty() ? xs0 : xs_mean(Ey, KA.K, p.a, B_EQ, p.ce, p.ca, DTF, 6);
  auto xsB = xs_mean(Ey, KB.K, p.a, B_EQ, p.ce, p.ca, DTF, 6);
  std::vector<double> bA = b0, bB = b0;
  if (var == "mp")
    for (int i = 0; i < N; ++i) {
      bA[i] = b0[i] + p.a * (xsA[i] - xs0[i]);
      bB[i] = b0[i] + p.a * (xsB[i] - xs0[i]);
    }
  Nd<int64_t> o1({1, size_t(nwy)}), o3({1, size_t(3 * nwy)});
  for (int k = 0; k < nwy; ++k) o1.v[k] = k;
  for (int k = 0; k < 3 * nwy; ++k) o3.v[k] = k % nwy;
  auto run = [&](const Nd<double>& S, const Nd<int64_t>& od, int ksw, bool store) {
    return struct_ensemble(Ey, F.wy.Py, KA.K, KB.K, od, S, ksw, DY, DC, p.kappa, p.a, bA, bB, p.ce, p.ca, DTF, eps2, {}, {}, {},
                           {}, TAN_BETA, store);
  };
  auto S0 = run(Nd<double>({1, size_t(N)}, 0.0), o3, 1000000000, false).Send;
  auto m0 = run(S0, o1, 1000000000, true).smean;
  auto m1 = run(S0, o1, 0, true).smean;
  Effect e;
  e.d = Nd<double>({size_t(nwy), size_t(N)});
  for (size_t k = 0; k < e.d.v.size(); ++k) e.d.v[k] = double(m1.v[k] - m0.v[k]);
  e.xs.resize(N);
  for (int i = 0; i < N; ++i) e.xs[i] = xsB[i] - xsA[i];
  std::vector<double> acc(N, 0.0);
  for (size_t w = 0; w < Ey.size(); ++w)
    for (int i = 0; i < N; ++i) {
      const double k = KB.K.v[w * N + i];
      acc[i] += Ey.v[w] * (k * k);
    }
  const double tot = pairwise_sum(Ey.data(), Ey.size());
  e.K.resize(N);
  for (int i = 0; i < N; ++i) e.K[i] = std::sqrt(acc[i] / tot);
  return e;
}

struct Site {
  std::string id, name;
  double lat, az;
  int n50, N;
  std::vector<Q> st;
  SiteForcing F;
};

std::vector<std::unique_ptr<Site>> load_sites(const Json& S) {
  Json G = Json::load(outdir() + "/reg_geometry.json");
  std::vector<std::unique_ptr<Site>> out;
  for (auto& [bid, v] : S.items()) {
    auto s = std::make_unique<Site>();
    s->id = bid;
    s->name = v.at("name").str();
    for (auto& r : G.elems())
      if (r.at("id").str() == bid) {
        s->lat = r.at("lat").num();
        s->az = r.at("normal_azimuth_deg").num();
        s->n50 = int(r.at("n").integer());
      }
    s->N = int(std::nearbyint(s->n50 * 50.0 / DY));
    for (auto& q : v.at("st").elems()) s->st.push_back({q.at("kind").str(), q.at("s1").num(), q.at("s2").num(), q.at("X").num()});
    out.push_back(std::move(s));
  }
  tbb::parallel_for(size_t(0), out.size(), [&](size_t k) { out[k]->F.init(out[k]->lat, out[k]->az); });
  return out;
}

// ------------------------------------------------------------------ numpy helpers for the measured data
double nm_nanmean(const double* a, size_t n, size_t stride = 1) {
  std::vector<double> z(n);
  size_t c = 0;
  for (size_t i = 0; i < n; ++i) {
    const double x = a[i * stride];
    if (std::isnan(x)) z[i] = 0.0;
    else { z[i] = x; ++c; }
  }
  return c ? pairwise_sum(z.data(), n) / double(c) : std::nan("");
}
double nm_nanstd(const std::vector<double>& a) {
  std::vector<double> z(a.size());
  size_t c = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    z[i] = std::isnan(a[i]) ? 0.0 : a[i];
    c += !std::isnan(a[i]);
  }
  if (!c) return std::nan("");
  const double avg = pairwise_sum(z.data(), z.size()) / double(c);
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = std::isnan(a[i]) ? 0.0 : a[i] - avg;
    z[i] = d * d;
  }
  return std::sqrt(pairwise_sum(z.data(), z.size()) / double(c));
}
double nm_nanmedian(std::vector<double> v) { return median(dropnan(v)); }
double nm_mean(const std::vector<double>& a) { return pairwise_sum(a.data(), a.size()) / double(a.size()); }
// column-wise nanmean of the rows `rows` of a (R, C) array: numpy reduces axis 0 row by row
std::vector<double> nanmean_rows(const Nd<double>& a, const std::vector<size_t>& rows) {
  const size_t C = a.dim(1);
  std::vector<double> s(C, 0.0), c(C, 0.0);
  for (size_t r : rows)
    for (size_t j = 0; j < C; ++j) {
      const double x = a(r, j);
      s[j] += std::isnan(x) ? 0.0 : x;
      c[j] += !std::isnan(x);
    }
  for (size_t j = 0; j < C; ++j) s[j] = c[j] > 0 ? s[j] / c[j] : std::nan("");
  return s;
}
// np.polyfit(x, y, deg) via the scaled Vandermonde matrix
std::vector<double> polyfit(const std::vector<double>& x, const std::vector<double>& y, int deg) {
  const size_t n = x.size(), p = deg + 1;
  std::vector<double> V(n * p), scale(p, 0.0);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j) V[i * p + j] = std::pow(x[i], double(deg - int(j)));
  for (size_t j = 0; j < p; ++j) {
    std::vector<double> c(n);
    for (size_t i = 0; i < n; ++i) c[i] = V[i * p + j] * V[i * p + j];
    scale[j] = std::sqrt(pairwise_sum(c.data(), n));
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j) V[i * p + j] /= scale[j];
  auto c = lstsq(V, y, n, p);
  for (size_t j = 0; j < p; ++j) c[j] /= scale[j];
  return c;
}
double polyval(const std::vector<double>& c, double x) {
  double y = 0.0;
  for (double cv : c) y = y * x + cv;
  return y;
}
Json num_or_none(double x) { return std::isfinite(x) ? Json(x) : Json(); }

// salient_measure.advance: the operator A on a profile v(s)
std::vector<double> advance(const std::vector<double>& s, const std::vector<double>& v, const std::vector<Q>& st, double lo, double hi) {
  std::vector<double> xs, ys;
  for (size_t i = 0; i < s.size(); ++i)
    if (s[i] >= lo && s[i] <= hi && std::isfinite(v[i])) { xs.push_back(s[i]); ys.push_back(v[i]); }
  if (xs.size() < 12) return std::vector<double>(st.size(), std::nan(""));
  auto c = polyfit(xs, ys, 2);
  std::vector<double> d(s.size());
  for (size_t i = 0; i < s.size(); ++i) d[i] = v[i] - polyval(c, s[i]);
  auto mean = [&](double a, double b) {
    std::vector<double> sel;
    bool any = false;
    for (size_t i = 0; i < s.size(); ++i)
      if (s[i] >= a && s[i] <= b) {
        sel.push_back(d[i]);
        any = any || std::isfinite(d[i]);
      }
    return any ? nm_nanmean(sel.data(), sel.size()) : std::nan("");
  };
  std::vector<double> out;
  for (size_t i = 0; i < st.size(); ++i) {
    const auto& q = st[i];
    const double B = q.s2 - q.s1, cen = 0.5 * (q.s1 + q.s2);
    const double left = i > 0 ? 0.5 * (st[i - 1].s2 + q.s1) : q.s1 - 60.0;
    const double right = i + 1 < st.size() ? 0.5 * (q.s2 + st[i + 1].s1) : q.s2 + 60.0;
    std::vector<double> refs;
    for (double x : {left, right})
      if (lo <= x && x <= hi) refs.push_back(mean(x - 15, x + 15));
    out.push_back(refs.empty() ? std::nan("") : mean(cen - B / 4, cen + B / 4) - nm_nanmean(refs.data(), refs.size()));
  }
  return out;
}

// ------------------------------------------------------------------ model mode
void model_mode() {
  Json S = Json::load(outdir() + "/salient_structures.json");
  auto sites = load_sites(S);
  struct V { std::string pset, var; double k2k1, kt; };
  const std::vector<V> VARS = {{"calibrated", "mp", 0.5, 0.6}, {"calibrated", "mp", 0.0, 0.6}, {"calibrated", "mp", 1.0, 0.6},
                               {"calibrated", "mp", 0.5, 0.4}, {"calibrated", "mp", 0.5, 0.8}, {"idealised", "mp", 0.5, 0.6},
                               {"idealised", "full", 0.5, 0.6}, {"calibrated", "full", 0.5, 0.6}};
  const size_t nt = sites.size() * VARS.size();
  std::vector<Effect> E(nt);
  tbb::parallel_for(size_t(0), nt, [&](size_t k) {
    auto& s = *sites[k / VARS.size()];
    const auto& v = VARS[k % VARS.size()];
    E[k] = effect(s.F, s.N, {}, layout(s.st, v.kt), v.pset, v.var, v.k2k1);
  });
  Npz z;
  auto f1 = [](double x) { char b[16]; std::snprintf(b, sizeof b, "%.1f", x); return std::string(b); };
  for (size_t k = 0; k < nt; ++k) {
    auto& s = *sites[k / VARS.size()];
    const auto& v = VARS[k % VARS.size()];
    const auto& e = E[k];
    const std::string key = s.id + "|" + v.pset + "|" + v.var + "|" + repr(v.k2k1) + "|" + repr(v.kt);
    std::vector<float> d32(e.d.v.begin(), e.d.v.end());
    z.add(key, d32, e.d.shape);
    z.add(key + "|xs", e.xs);
    z.add(key + "|K", e.K);
    const size_t N = s.N;
    std::vector<double> a10(N, 0.0);
    for (size_t y = 5; y < 15; ++y)
      for (size_t i = 0; i < N; ++i) a10[i] += e.d(y, i);
    for (auto& x : a10) x /= 10.0;
    const double kmin = *std::min_element(e.K.begin(), e.K.end());
    std::printf("%s %s %-4s K2/K1 %s Kt %s | energy kept behind (min) %.2f | change at age 10: max %+5.1f min %+5.1f mean %+5.2f | age 3: max %+5.1f | cross-shore shift max %+6.1f\n",
                s.id.c_str(), v.pset.c_str(), v.var.c_str(), f1(v.k2k1).c_str(), f1(v.kt).c_str(), kmin * kmin,
                *std::max_element(a10.begin(), a10.end()), *std::min_element(a10.begin(), a10.end()), nm_mean(a10),
                *std::max_element(e.d.row(2), e.d.row(2) + N), *std::max_element(e.xs.begin(), e.xs.end()));
  }
  z.save(outdir() + "/salient_model.npz");
}

// ------------------------------------------------------------------ compare mode
struct Obs {
  Nd<double> wl;
  std::vector<int64_t> year;
  std::vector<double> t;
  std::vector<char> valid;
  std::vector<double> s;
};
struct Yearly {
  Nd<double> Y;
  std::vector<double> nsc, sd;
  double amp;
};
Yearly yearly(const Obs& o, const std::vector<char>& core) {
  const size_t ns = o.wl.dim(0), nt = o.wl.dim(1);
  std::vector<double> m(ns);
  for (size_t r = 0; r < ns; ++r) {
    std::vector<double> sel;
    for (size_t j = 0; j < nt; ++j)
      if (core[j]) sel.push_back(o.wl(r, j));
    m[r] = nm_nanmean(sel.data(), sel.size());
  }
  std::set<int64_t> yset;
  for (size_t r = 0; r < ns; ++r)
    if (std::isfinite(m[r])) yset.insert(o.year[r]);
  std::vector<int64_t> ys(yset.begin(), yset.end());
  const size_t p = ys.size() + 2;
  std::vector<double> X, yv;
  for (size_t r = 0; r < ns; ++r) {
    if (!std::isfinite(m[r])) continue;
    for (auto yy : ys) X.push_back(o.year[r] == yy ? 1.0 : 0.0);
    X.push_back(std::sin(2 * NPI * o.t[r]));
    X.push_back(std::cos(2 * NPI * o.t[r]));
    yv.push_back(m[r]);
  }
  auto beta = lstsq(X, yv, yv.size(), p);
  const double bs = beta[p - 2], bc = beta[p - 1];
  Nd<double> adj = o.wl;
  for (size_t r = 0; r < ns; ++r) {
    const double seas = bs * std::sin(2 * NPI * o.t[r]) + bc * std::cos(2 * NPI * o.t[r]);
    for (size_t j = 0; j < nt; ++j) adj(r, j) = o.wl(r, j) - seas;
  }
  Yearly Yy;
  Yy.Y = Nd<double>({YEARS.size(), nt}, std::nan(""));
  Yy.nsc.assign(YEARS.size(), 0.0);
  Yy.sd.assign(YEARS.size(), std::nan(""));
  for (size_t i = 0; i < YEARS.size(); ++i) {
    std::vector<size_t> rows;
    for (size_t r = 0; r < ns; ++r)
      if (o.year[r] == YEARS[i]) rows.push_back(r);
    if (rows.size() < 3) continue;
    for (size_t j = 0; j < nt; ++j) {
      std::vector<double> col;
      for (size_t r : rows) col.push_back(adj(r, j));
      Yy.Y(i, j) = nm_nanmedian(col);
    }
    Yy.nsc[i] = double(rows.size());
    std::vector<double> mm;
    for (size_t r : rows) {
      std::vector<double> sel;
      for (size_t j = 0; j < nt; ++j)
        if (core[j]) sel.push_back(adj(r, j));
      mm.push_back(nm_nanmean(sel.data(), sel.size()));
    }
    Yy.sd[i] = nm_nanstd(mm);
  }
  Yy.amp = std::hypot(bs, bc);
  return Yy;
}

std::vector<double> zone_mean(const Nd<double>& Y, const std::vector<char>& mask) {
  std::vector<double> z(Y.dim(0));
  for (size_t i = 0; i < Y.dim(0); ++i) {
    std::vector<double> sel;
    for (size_t j = 0; j < Y.dim(1); ++j)
      if (mask[j]) sel.push_back(Y(i, j));
    z[i] = nm_nanmean(sel.data(), sel.size());
  }
  return z;
}

struct Change { double d, se; long long na, nb; };
Change change(const Yearly& y, const std::vector<char>& mask, std::pair<int, int> pre, std::pair<int, int> post) {
  auto z = zone_mean(y.Y, mask);
  std::vector<double> a, b;
  for (size_t i = 0; i < YEARS.size(); ++i) {
    if (!std::isfinite(z[i])) continue;
    if (YEARS[i] >= pre.first && YEARS[i] <= pre.second) a.push_back(z[i]);
    if (YEARS[i] >= post.first && YEARS[i] <= post.second) b.push_back(z[i]);
  }
  const double ma = nm_mean(a), mb = nm_mean(b);
  const long long dof = (long long)a.size() + (long long)b.size() - 2;
  double s_year = 0.0;
  if (dof >= 1) {
    std::vector<double> da(a.size()), db(b.size());
    for (size_t i = 0; i < a.size(); ++i) da[i] = (a[i] - ma) * (a[i] - ma);
    for (size_t i = 0; i < b.size(); ++i) db[i] = (b[i] - mb) * (b[i] - mb);
    s_year = std::sqrt((pairwise_sum(da.data(), da.size()) + pairwise_sum(db.data(), db.size())) / double(dof));
  }
  std::vector<double> q(YEARS.size());
  for (size_t i = 0; i < YEARS.size(); ++i) q[i] = y.sd[i] / std::sqrt(std::max(y.nsc[i], 1.0));
  const double s_scene = nm_nanmean(q.data(), q.size());
  const double s = std::max(s_year, s_scene);
  return {mb - ma, s * std::sqrt(1.0 / a.size() + 1.0 / b.size()), (long long)a.size(), (long long)b.size()};
}
Json change_json(const Change& c, bool full = true) {
  Json a = Json::array();
  a.push(Json(c.d));
  a.push(Json(c.se));
  if (full) { a.push(Json(c.na)); a.push(Json(c.nb)); }
  return a;
}

struct Zones {
  std::vector<std::pair<std::string, std::vector<char>>> z;  // field, near, both
  const std::vector<char>& operator[](const std::string& k) const {
    for (auto& p : z)
      if (p.first == k) return p.second;
    throw std::runtime_error("zone " + k);
  }
};
Zones zones(const std::vector<double>& s, const std::vector<Q>& st, const std::vector<char>& valid) {
  const size_t n = s.size();
  std::vector<char> f(n), near(n), both(n), fv(n);
  for (size_t i = 0; i < n; ++i) {
    const bool fi = s[i] >= st.front().s1 && s[i] <= st.back().s2;
    const bool ni = !fi && s[i] >= st.front().s1 - 300.0 && s[i] <= st.back().s2 + 300.0;
    fv[i] = fi && valid[i];
    near[i] = ni && valid[i];
    both[i] = (fi || ni) && valid[i];
  }
  return Zones{{{"field", fv}, {"near", near}, {"both", both}}};
}

std::vector<double> on_transects(const std::vector<double>& d, const std::vector<double>& s) {
  std::vector<double> xp(d.size());
  for (size_t i = 0; i < d.size(); ++i) xp[i] = (double(i) + 0.5) * DY;
  std::vector<double> o(s.size());
  for (size_t k = 0; k < s.size(); ++k) o[k] = np_interp(s[k], xp, d);
  return o;
}
std::vector<double> rows_mean(const Nd<double>& d, size_t a, size_t b) {
  std::vector<double> m(d.dim(1), 0.0);
  for (size_t y = a; y < b; ++y)
    for (size_t i = 0; i < d.dim(1); ++i) m[i] += d(y, i);
  for (auto& x : m) x /= double(b - a);
  return m;
}
double masked_mean(const std::vector<double>& v, const std::vector<char>& m) {
  std::vector<double> sel;
  for (size_t i = 0; i < v.size(); ++i)
    if (m[i]) sel.push_back(v[i]);
  return nm_mean(sel);
}

struct Event { std::vector<int> nw; std::pair<int, int> pre, post; int built; };
const std::vector<std::pair<std::string, Event>> EVENTS = {
    {"B027", {{0, 1, 2}, {2017, 2018}, {2022, 2025}, 2020}},
    {"B015", {{0, 1}, {2017, 2020}, {2024, 2026}, 2023}},
    {"B024", {{0, 1}, {2017, 2017}, {2021, 2026}, 2019}},
    {"B059", {{3, 4}, {2018, 2020}, {2023, 2026}, 2022}}};
const std::map<std::string, double> FILL = {{"B059", 86000.0}, {"B027", 40000.0}, {"B101", 145000.0}};
const std::vector<std::pair<std::string, std::string>> VARIANTS = {
    {"calibrated", "mp"}, {"idealised", "mp"}, {"idealised", "full"}, {"calibrated", "full"}};

// ordered npz content where a later assignment keeps the position of the first (Python dict)
struct Prof {
  std::vector<std::string> keys;
  std::map<std::string, Nd<double>> v;
  void set(const std::string& k, Nd<double> a) {
    if (!v.count(k)) keys.push_back(k);
    v[k] = std::move(a);
  }
  void set(const std::string& k, const std::vector<double>& a) { set(k, Nd<double>({a.size()}, a)); }
};

void compare_mode() {
  const double H_ACT = 10.0;
  Json S = Json::load(outdir() + "/salient_structures.json");
  Json O = Json::load(outdir() + "/salient_obs.json");
  auto Z = load_npz(outdir() + "/salient_obs.npz");
  auto sites = load_sites(S);
  auto site = [&](const std::string& b) -> Site& {
    for (auto& s : sites)
      if (s->id == b) return *s;
    throw std::runtime_error("site " + b);
  };
  std::map<std::string, Obs> obs;
  for (auto& s : sites) {
    Obs o;
    o.wl = Nd<double>::from(Z.at(s->id + "|wl"));
    o.year = Z.at(s->id + "|year").as<int64_t>();
    for (auto& d : Z.at(s->id + "|date").strings()) {
      const int y = std::stoi(d.substr(0, 4));
      const unsigned mo = std::stoi(d.substr(5, 2)), da = std::stoi(d.substr(8, 2));
      o.t.push_back(double(days_from_civil(y, mo, da) - days_from_civil(y, 1, 1)) / 365.25);
    }
    auto vv = Z.at(s->id + "|valid").as<double>();
    for (double x : vv) o.valid.push_back(x != 0.0);
    o.s = Z.at(s->id + "|s").as<double>();
    obs[s->id] = std::move(o);
  }
  // all model runs first (parallel)
  struct Task { std::string bid; Layout pre, all; std::string pset, var; double k2k1; Effect e; };
  std::vector<Task> tasks;
  for (auto& [bid, ev] : EVENTS) {
    auto& st = site(bid).st;
    std::vector<Q> pre;
    for (size_t i = 0; i < st.size(); ++i)
      if (std::find(ev.nw.begin(), ev.nw.end(), int(i)) == ev.nw.end()) pre.push_back(st[i]);
    for (auto& [ps, var] : VARIANTS) tasks.push_back({bid, layout(pre), layout(st), ps, var, 0.5, {}});
  }
  struct Col { std::string lab, pset, var; double kk; };
  const std::vector<Col> COLS = {{"mp0", "calibrated", "mp", 0.0}, {"mp", "calibrated", "mp", 0.5}, {"mp1", "calibrated", "mp", 1.0},
                                 {"mpi", "idealised", "mp", 0.5}, {"fulli", "idealised", "full", 0.5}};
  for (auto& [bid, v] : S.items()) {
    if (bid == "B015") continue;
    for (auto& c : COLS) tasks.push_back({bid, {}, layout(site(bid).st), c.pset, c.var, c.kk, {}});
  }
  tbb::parallel_for(size_t(0), tasks.size(), [&](size_t k) {
    auto& t = tasks[k];
    auto& s = site(t.bid);
    t.e = effect(s.F, s.N, t.pre, t.all, t.pset, t.var, t.k2k1);
  });
  size_t ti = 0;

  Json out = Json::object();
  out["events"] = Json::object();
  out["advance"] = Json::array();
  out["songdo"] = Json::object();
  out["sites"] = Json::object();
  Prof prof;
  std::printf("== Part 1. structures built 2018-2023: change of the mean waterline, after minus before [m]\n");
  for (auto& [bid, ev] : EVENTS) {
    auto& s = site(bid);
    const auto& o = obs[bid];
    auto zn = zones(o.s, s.st, o.valid);
    auto Y = yearly(o, zn["both"]);
    std::vector<size_t> ipre, ipost;
    for (size_t i = 0; i < YEARS.size(); ++i) {
      if (YEARS[i] >= ev.pre.first && YEARS[i] <= ev.pre.second) ipre.push_back(i);
      if (YEARS[i] >= ev.post.first && YEARS[i] <= ev.post.second) ipost.push_back(i);
    }
    auto mpost = nanmean_rows(Y.Y, ipost), mpre = nanmean_rows(Y.Y, ipre);
    std::vector<double> dprof(mpost.size());
    for (size_t j = 0; j < dprof.size(); ++j) dprof[j] = mpost[j] - mpre[j];
    Json r = Json::object();
    r["name"] = S.at(bid).at("name");
    r["pre"] = Json(std::vector<int>{ev.pre.first, ev.pre.second});
    r["post"] = Json(std::vector<int>{ev.post.first, ev.post.second});
    r["built"] = Json(ev.built);
    r["seasonal_amplitude"] = Json(Y.amp);
    r["obs"] = Json::object();
    r["model"] = Json::object();
    Json len = Json::object();
    for (auto& [k, m] : zn.z) {
      size_t c = 0;
      for (char x : m) c += x;
      len[k] = Json(double(c) * 10.0);
    }
    r["length"] = len;
    std::map<std::string, Change> ch;
    for (auto& [k, m] : zn.z) {
      ch[k] = change(Y, m, ev.pre, ev.post);
      r["obs"][k] = change_json(ch[k]);
    }
    Json vol = Json::object();
    for (auto& [k, m] : zn.z) {
      std::vector<double> sel;
      for (size_t j = 0; j < m.size(); ++j)
        if (m[j]) sel.push_back(std::isnan(dprof[j]) ? 0.0 : dprof[j]);
      vol[k] = Json(pairwise_sum(sel.data(), sel.size()) * 10.0 * H_ACT);
    }
    r["obs_volume_m3"] = vol;
    const int a1 = std::max(ev.post.first - ev.built, 1), a2 = ev.post.second - ev.built;
    prof.set(bid + "|s", o.s);
    prof.set(bid + "|obs", dprof);
    prof.set(bid + "|Y", Y.Y);
    for (auto& [ps, var] : VARIANTS) {
      auto& t = tasks[ti++];
      auto dm = on_transects(rows_mean(t.e.d, a1 - 1, a2), o.s);
      Json mj = Json::object();
      for (auto& [k, m] : zn.z) mj[k] = Json(masked_mean(dm, m));
      mj["xs_shift_max"] = Json(*std::max_element(t.e.xs.begin(), t.e.xs.end()));
      r["model"][ps + "|" + var] = mj;
      prof.set(bid + "|" + ps + "|" + var, dm);
    }
    out["events"][bid] = r;
    std::printf("%s %-10s built %d | before %d-%d (%lld yr) after %d-%d (%lld yr), model age %d-%d | seasonal amplitude %.1f m\n", bid.c_str(),
                s.name.c_str(), ev.built, ev.pre.first, ev.pre.second, ch["field"].na, ev.post.first, ev.post.second, ch["field"].nb, a1, a2, Y.amp);
    for (const char* k : {"field", "near", "both"}) {
      std::printf("   %-5s (%4.0f m) measured %+5.1f +- %.1f | ", k, r.at("length").at(k).num(), ch[k].d, ch[k].se);
      for (size_t q = 0; q < VARIANTS.size(); ++q)
        std::printf("%s%s-%s %+5.1f", q ? " | " : "", VARIANTS[q].first.substr(0, 3).c_str(), VARIANTS[q].second.c_str(),
                    r.at("model").at(VARIANTS[q].first + "|" + VARIANTS[q].second).at(k).num());
      std::printf(" | volume of the measured change %+.0f m3\n", vol.at(k).num());
    }
  }

  std::printf("\n== Part 2. advance A behind structures at least four years old, 2023-2026 [m]: measured | model mp (calibrated, K2/K1 0 / 0.5 / 1) | mp idealised | full idealised\n");
  for (auto& [bid, v] : S.items()) {
    if (bid == "B015") continue;
    auto& s = site(bid);
    const auto& o = obs[bid];
    const double lo = O.at(bid).at("lo").num(), hi = O.at(bid).at("hi").num();
    bool is_ev = false;
    for (auto& e : EVENTS) is_ev = is_ev || e.first == bid;
    const size_t ag0 = is_ev ? 4 : 20, ag1 = is_ev ? 8 : 41;
    std::map<std::string, std::vector<double>> colv;
    for (auto& c : COLS) {
      auto& t = tasks[ti++];
      auto dm = on_transects(rows_mean(t.e.d, ag0, std::min<size_t>(ag1, t.e.d.dim(0))), o.s);
      colv[c.lab] = advance(o.s, dm, s.st, lo, hi);
      prof.set(bid + "|static|" + c.lab, dm);
    }
    auto Y = yearly(o, o.valid);
    prof.set(bid + "|s", o.s);
    prof.set(bid + "|Y", Y.Y);
    prof.set(bid + "|late", nanmean_rows(Y.Y, {6, 7, 8, 9}));
    for (size_t i = 0; i < s.st.size(); ++i) {
      const auto& q = s.st[i];
      Json row = Json::object();
      row["id"] = Json(bid);
      row["name"] = v.at("name");
      row["kind"] = Json(q.kind);
      row["B"] = Json(q.s2 - q.s1);
      row["X"] = Json(q.X);
      row["s1"] = Json(q.s1);
      row["s2"] = Json(q.s2);
      row["A"] = O.at(bid).at("A_late_mean")[i];
      row["se"] = O.at(bid).at("A_late_se")[i];
      Json ay = Json::array();
      std::vector<double> ya;
      for (auto& yr : O.at(bid).at("A_year").elems()) {
        ay.push(yr[i]);
        ya.push_back(yr[i].num());
      }
      row["A_by_year"] = ay;
      row["old"] = Json(!is_ev);
      for (auto& c : COLS) row[c.lab] = Json(colv[c.lab][i]);
      row["sd_years"] = Json(nm_nanstd(ya));
      std::printf("%s %-10s %s B %3.0f X %3.0f B/X %.1f | %+5.1f +- %.1f (sd between years %.1f) | %+5.1f %+5.1f %+5.1f | %+5.1f | %+5.1f\n",
                  bid.c_str(), s.name.c_str(), q.kind.c_str(), q.s2 - q.s1, q.X, (q.s2 - q.s1) / q.X, row.at("A").num(), row.at("se").num(),
                  row.at("sd_years").num(), colv["mp0"][i], colv["mp"][i], colv["mp1"][i], colv["mpi"][i], colv["fulli"][i]);
      out["advance"].push(row);
    }
  }
  {
    const auto& adv = out.at("advance").elems();
    Json summ = Json::object();
    for (std::string lab : {"all", "submerged", "emerged"}) {
      std::vector<const Json*> rs;
      for (auto& r : adv) {
        if (!std::isfinite(r.at("A").num())) continue;
        if (lab == "submerged" && r.at("kind").str() != "sub") continue;
        if (lab == "emerged" && r.at("kind").str() != "em") continue;
        rs.push_back(&r);
      }
      std::vector<double> A;
      size_t pos = 0;
      for (auto* r : rs) { A.push_back(r->at("A").num()); pos += r->at("A").num() > 0; }
      Json o = Json::object();
      o["n"] = Json((long long)A.size());
      o["median"] = Json(np_median(A));
      o["mean"] = Json(nm_mean(A));
      o["share_positive"] = Json(double(pos) / double(A.size()));
      Json mj = Json::object();
      std::printf("   %-9s n %2zu | measured median %+5.1f mean %+5.1f share positive %.2f | model median:", lab.c_str(), A.size(), np_median(A), nm_mean(A),
                  double(pos) / double(A.size()));
      for (auto& c : COLS) {
        std::vector<double> v;
        for (auto* r : rs) v.push_back(r->at(c.lab).num());
        mj[c.lab] = Json(nm_nanmedian(v));
        std::printf(" %s %+5.1f", c.lab.c_str(), nm_nanmedian(v));
      }
      std::printf("\n");
      o["model"] = mj;
      summ[lab] = o;
    }
    out["advance_summary"] = summ;
  }

  std::printf("\n== Part 3. beaches without new structures: change 2017-2019 -> 2022-2025 [m]\n");
  out["controls"] = Json::object();
  for (std::string bid : {"B039", "B075", "B078", "B109"}) {
    auto& s = site(bid);
    const auto& o = obs[bid];
    auto zn = zones(o.s, s.st, o.valid);
    auto Y = yearly(o, zn["both"]);
    Json c = Json::object();
    c["name"] = S.at(bid).at("name");
    std::printf("   %s %-10s ", bid.c_str(), s.name.c_str());
    int q = 0;
    for (auto& [k, m] : zn.z) {
      auto cc = change(Y, m, {2017, 2019}, {2022, 2025});
      c[k] = change_json(cc, false);
      std::printf("%s%s %+5.1f +- %.1f", q++ ? " | " : "", k.c_str(), cc.d, cc.se);
    }
    std::printf("\n");
    out["controls"][bid] = c;
  }

  std::printf("\n== Part 4. Songdo: seasonally adjusted mean waterline by year [m] (submerged breakwaters older than the record; jump = nourishment)\n");
  {
    const std::string bid = "B101";
    auto& s = site(bid);
    const auto& o = obs[bid];
    auto zn = zones(o.s, s.st, o.valid);
    auto Y = yearly(o, zn["both"]);
    Json sd = Json::object();
    for (const char* k : {"field", "near", "both"}) {
      auto z = zone_mean(Y.Y, zn[k]);
      Json a = Json::array();
      std::printf("   %-5s", k);
      for (double x : z) {
        a.push(num_or_none(x));
        if (std::isfinite(x)) std::printf(" %+6.1f", x);
        else std::printf("      -");
      }
      std::printf("\n");
      sd[k] = a;
    }
    auto cj = change(Y, zn["both"], {2018, 2020}, {2021, 2026});
    size_t nb = 0;
    for (char x : zn["both"]) nb += x;
    const double h_eff = FILL.at(bid) / (cj.d * double(nb) * 10.0);
    auto zb = zone_mean(Y.Y, zn["both"]);
    std::vector<double> xx = {0, 1, 2, 3, 4, 5}, yy(zb.begin() + 4, zb.end());
    sd["jump"] = Json(cj.d);
    sd["jump_se"] = Json(cj.se);
    sd["length"] = Json(double(nb) * 10.0);
    sd["fill"] = Json(FILL.at(bid));
    sd["h_eff"] = Json(h_eff);
    sd["trend_after"] = Json(polyfit(xx, yy, 1)[0]);
    out["songdo"] = sd;
    std::printf("   advance 2018-2020 -> 2021-2026: %+.1f +- %.1f m over %.0f m; reported fill %.0f m3 -> %.1f m3 per metre of beach and metre of advance; trend 2021-2026 %+.2f m/yr\n",
                cj.d, cj.se, double(nb) * 10.0, FILL.at(bid), h_eff, sd.at("trend_after").num());
    std::printf("\n== volume of the measured change (field + next 300 m) against the reported fill [m3]\n");
    for (auto& [b, ev] : EVENTS) {
      Json& r = out["events"][b];
      const double v10 = r.at("obs_volume_m3").at("both").num();
      r["volume_low"] = Json(v10 * h_eff / H_ACT);
      r["fill"] = FILL.count(b) ? Json(FILL.at(b)) : Json();
      char fb[32] = "not found";
      if (FILL.count(b)) std::snprintf(fb, sizeof fb, "%.0f", FILL.at(b));
      std::printf("   %s %-10s %+8.0f (height 10 m) %+8.0f (height %.1f m, Songdo) | reported fill %s\n", b.c_str(), site(b).name.c_str(), v10,
                  r.at("volume_low").num(), h_eff, fb);
    }
  }
  save_json(out, outdir() + "/salient_compare.json", true);
  Npz z;
  for (auto& k : prof.keys) npz_add(z, k, prof.v[k]);
  z.save(outdir() + "/salient_profiles.npz");
}
}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "compare";
  auto t0 = std::chrono::steady_clock::now();
  if (mode == "model") model_mode();
  else compare_mode();
  std::printf("seconds %.0f\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

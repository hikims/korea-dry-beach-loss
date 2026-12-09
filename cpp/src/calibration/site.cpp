#include "coast/calibration/site.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "coast/model.hpp"
#include "coast/paths.hpp"
#include "coast/stats.hpp"
#include "coast/waves.hpp"

namespace coast::cal {

namespace {
constexpr double NPY_PI = 3.141592653589793238462643383279502884;
double radians(double x) { return x * (NPY_PI / 180.0); }
const double NaN = std::nan("");
}  // namespace

const char* const NAMES[5] = {"a", "c_ero", "c_acc", "kappa", "delta_deg"};
const double LO[5] = {-0.08, -3.0, -3.0, 30.0, -30.0};
const double HI[5] = {-0.001, -0.005, -0.005, 60000.0, 30.0};

// ---------------------------------------------------------------- configuration
SiteCfg site_config(const std::string& key) {
  SiteCfg c;
  c.key = key;
  // $COAST_CAL_ROOT replaces <project>/calibration (verification runs in a scratch folder)
  if (const char* r = std::getenv("COAST_CAL_ROOT")) c.root = r;
  else c.root = project_root() + "/calibration";
  c.waves = "data/waves_era5.csv";
  auto per = [](const char* a, const char* b) {
    Period p;
    p.defined = true;
    p.t0 = parse_hours(a);
    p.t1 = parse_hours(b);
    return p;
  };
  if (key == "gungchon") {
    c.name = "Gungchon-Wonpyeong-Chogok";
    c.sensor = "landsat";
    c.lat = 37.31;
    c.lon = 129.28;
    c.out = "out";
    c.fig = "fig";
    c.sds = "out/sds_landsat.npz";
    c.pos_key = "pos";
    c.origin_name = "Gungchon";
    c.end_names = {"NW", "SE"};
    c.regressors = {"trend", "setup"};
    c.baselines = {{"trend", {"trend"}},
                   {"setup", {"trend", "setup"}},
                   {"seasonal_setup", {"trend", "setup", "cos", "sin"}},
                   {"sun_setup", {"trend", "setup", "sun"}}};
    c.periods[0] = per("1984-01-01", "2002-01-01");
    c.periods[1] = per("2002-01-01", "2010-01-01");
    c.periods[2] = per("2010-01-01", "2026-01-01");
    c.period_names[0] = "calibration 1984–2001";
    c.period_names[1] = "blind test 2002–2009";
    c.period_names[2] = "after works 2010–2025";
  } else if (key == "mangsang") {
    c.name = "Mangsang-Okgye";
    c.sensor = "s2";
    c.lat = 37.60;
    c.lon = 129.08;
    c.out = "out_mangsang";
    c.fig = "fig_mangsang";
    c.sds = "out_mangsang/sds_s2.npz";
    c.pos_key = "pos_reg";
    c.origin_name = "Okgye port";
    c.end_names = {"NW", "SE"};
    c.boot_block_years = 0.25;
    c.regressors = {"setup"};
    c.baselines = {{"mean", {}}, {"setup", {"setup"}}, {"trend_setup", {"trend", "setup"}}, {"sun_setup", {"setup", "sun"}}};
    c.twin_common = 4.2;
    c.twin_rotation = 3.8;
    c.twin_transect = 7.4;
    c.twin_setup = -1.12;
    c.twin_weak = {-0.0013, -0.078, -0.028, 470.0};
    c.periods[0] = per("2017-01-01", "2023-01-01");
    c.periods[1] = per("2023-01-01", "2026-01-01");
    c.period_names[0] = "calibration 2017–2022";
    c.period_names[1] = "blind test 2023–2025";
  } else {
    throw std::runtime_error("unknown site " + key);
  }
  return c;
}

SiteCfg site_from_args(int& argc, char** argv) {
  std::string key;
  if (const char* e = std::getenv("COAST_SITE")) key = e;
  int j = 1;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--site" && i + 1 < argc) {
      key = argv[++i];
    } else if (a.rfind("--site=", 0) == 0) {
      key = a.substr(7);
    } else {
      argv[j++] = argv[i];
    }
  }
  argc = j;
  if (key.empty()) key = "gungchon";
  return site_config(key);
}

// ---------------------------------------------------------------- time helpers
int year_of(int64_t h) {
  int y;
  unsigned m, d;
  int64_t days = h >= 0 ? h / 24 : -((-h + 23) / 24);
  civil_from_days(days, y, m, d);
  return y;
}
int month0_of(int64_t h) {
  int y;
  unsigned m, d;
  int64_t days = h >= 0 ? h / 24 : -((-h + 23) / 24);
  civil_from_days(days, y, m, d);
  return int(m) - 1;
}
int64_t year_start(int64_t h) { return days_from_civil(year_of(h), 1, 1) * 24; }
int64_t day_start(int64_t h) {
  int64_t days = h >= 0 ? h / 24 : -((-h + 23) / 24);
  return days * 24;
}

void npz_add_hours(Npz& z, const std::string& name, const std::vector<int64_t>& h) {
  z.add_raw(name, "<M8[h]", 8, {h.size()}, reinterpret_cast<const char*>(h.data()), h.size() * 8);
}

double wall_seconds() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

double py_round(double x, int nd) {
  if (!std::isfinite(x)) return x;
  char buf[512];
  std::snprintf(buf, sizeof buf, "%.*f", nd, x);
  return std::strtod(buf, nullptr);
}

std::vector<double> select(const std::vector<double>& v, const std::vector<uint8_t>& m) {
  std::vector<double> o;
  for (size_t i = 0; i < v.size(); ++i)
    if (m[i]) o.push_back(v[i]);
  return o;
}
std::vector<uint8_t> mask_and(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
  std::vector<uint8_t> o(a.size());
  for (size_t i = 0; i < a.size(); ++i) o[i] = a[i] && b[i];
  return o;
}
size_t count(const std::vector<uint8_t>& m) {
  size_t n = 0;
  for (auto x : m) n += x ? 1 : 0;
  return n;
}

double nanmean_flat(const std::vector<double>& v) {
  std::vector<double> a(v.size());
  size_t cnt = 0;
  for (size_t i = 0; i < v.size(); ++i) {
    if (std::isnan(v[i])) a[i] = 0.0;
    else { a[i] = v[i]; ++cnt; }
  }
  return np_sum(a) / double(cnt);
}

std::pair<double, double> polyfit_line(const std::vector<double>& x, const std::vector<double>& y) {
  const size_t n = x.size();
  // scaled Vandermonde [x, 1] as numpy, then least squares by Householder QR
  double s0 = 0.0, s1 = 0.0;
  {
    std::vector<double> xx(n);
    for (size_t i = 0; i < n; ++i) xx[i] = x[i] * x[i];
    s0 = std::sqrt(np_sum(xx));
    s1 = std::sqrt(double(n));
  }
  std::vector<double> A(2 * n);
  for (size_t i = 0; i < n; ++i) {
    A[2 * i] = x[i] / s0;
    A[2 * i + 1] = 1.0 / s1;
  }
  auto c = lstsq(A, y, n, 2);
  return {c[0] / s0, c[1] / s1};
}

double np_corr(const std::vector<double>& x, const std::vector<double>& y) {
  const size_t n = x.size();
  const double mx = np_mean(x), my = np_mean(y);
  double sxx = 0.0, syy = 0.0, sxy = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double a = x[i] - mx, b = y[i] - my;
    sxx += a * a;
    syy += b * b;
    sxy += a * b;
  }
  const double f = double(n) - 1.0;
  double r = (sxy / f) / std::sqrt(sxx / f) / std::sqrt(syy / f);
  return std::max(-1.0, std::min(1.0, r));
}

// ---------------------------------------------------------------- Site
namespace {
std::vector<double> nanmedian_cols(const Mat2& X) {
  const size_t n = X.dim(0), m = X.dim(1);
  std::vector<double> o(m);
  std::vector<double> col(n);
  for (size_t j = 0; j < m; ++j) {
    for (size_t i = 0; i < n; ++i) col[i] = X(i, j);
    o[j] = nanmedian(col);
  }
  return o;
}
}  // namespace

Site::Site(const SiteCfg& c, const std::string& pos_key) : cfg(c) {
  T = Json::load(cfg.path(cfg.out + "/transects.json"));
  NpzMap d = load_npz(cfg.path(cfg.sds));
  s = d.at("s").as<double>();
  N = (int)s.size();
  dy = s[1] - s[0];
  L = N * dy;
  ModelForcing f = load_forcing(cfg.path(cfg.waves), T.at("normal_azimuth_deg").num(), DTF);
  ftime = f.time;
  fE = f.E;
  fphi = f.phi;
  fH0 = f.H0;
  fT = f.T;

  const Array& ta = d.at("time");
  if (ta.descr != "<M8[s]") throw std::runtime_error("sds time: expected datetime64[s]");
  std::vector<int64_t> tsec = ta.as<int64_t>();
  const size_t n0 = tsec.size();
  std::vector<int64_t> th(n0);
  for (size_t i = 0; i < n0; ++i) th[i] = tsec[i] >= 0 ? tsec[i] / 3600 : -((-tsec[i] + 3599) / 3600);
  const Array& pa = d.at(pos_key.empty() ? cfg.pos_key : pos_key);
  Mat2 pos({n0, (size_t)N}, pa.as<double>());
  for (size_t i = 0; i < n0; ++i) {
    for (int j = 0; j < EDGE; ++j) pos(i, j) = NaN;
    for (int j = N - EDGE; j < N; ++j) pos(i, j) = NaN;
  }
  auto med = nanmedian_cols(pos);
  Mat2 dev({n0, (size_t)N});
  for (size_t i = 0; i < n0; ++i)
    for (int j = 0; j < N; ++j) dev(i, j) = pos(i, j) - med[j];
  std::vector<uint8_t> keep(n0);
  for (size_t i = 0; i < n0; ++i) {
    std::vector<double> row(dev.row(i), dev.row(i) + N);
    const double A = nanmedian(row);
    int nf = 0;
    for (int j = 0; j < N; ++j) nf += std::isfinite(dev(i, j)) ? 1 : 0;
    keep[i] = (nf >= 20) && (std::abs(A) < 45.0);
    for (int j = 0; j < N; ++j)
      if (std::abs(dev(i, j) - A) > 45.0) dev(i, j) = NaN;
  }
  auto plat = d.at("platform").strings();
  const size_t nk = count(keep);
  obs = Mat2({nk, (size_t)N});
  for (size_t i = 0, k = 0; i < n0; ++i) {
    if (!keep[i]) continue;
    t.push_back(th[i]);
    platform.push_back(plat[i]);
    std::copy(dev.row(i), dev.row(i) + N, obs.row(k));
    ++k;
  }
  const int64_t t2000 = parse_hours("2000-01-01T00");
  ty.resize(nk);
  for (size_t i = 0; i < nk; ++i) ty[i] = double(t[i] - t2000) / 8766.0;
  const int64_t t0 = ftime[0];
  idx.resize(nk);
  w.resize(nk);
  const int64_t nE = (int64_t)fE.size();
  for (size_t i = 0; i < nk; ++i) {
    const double dt = double(t[i] - t0);
    idx[i] = std::max<int64_t>((int64_t)std::nearbyint(dt / (DTF * EVERY)) - 1, 0);
    const int64_t k3 = std::clamp<int64_t>((int64_t)std::nearbyint(dt / DTF), 0, nE - 1);
    const double Tk = fT[k3];
    const double L0 = 9.81 * (Tk * Tk) / (2 * NPY_PI);
    w[i] = std::sqrt(fH0[k3] * L0);
  }
  nspin = int(SPIN_Y * HOURS_PER_YEAR / DTF);
  E.assign(fE.begin(), fE.begin() + nspin);
  E.insert(E.end(), fE.begin(), fE.end());
  phi0.assign(fphi.begin(), fphi.begin() + nspin);
  phi0.insert(phi0.end(), fphi.begin(), fphi.end());
  auto inper = [&](const Period& p) {
    std::vector<uint8_t> m(nk, 0);
    if (p.defined)
      for (size_t i = 0; i < nk; ++i) m[i] = t[i] >= p.t0 && t[i] < p.t1;
    return m;
  };
  m_cal = inper(cfg.periods[0]);
  m_val = inper(cfg.periods[1]);
  m_post = inper(cfg.periods[2]);
  std::vector<double> cs(nk), sn(nk), sun(nk);
  for (size_t i = 0; i < nk; ++i) {
    cs[i] = std::cos(2 * NPY_PI * ty[i]);
    sn[i] = std::sin(2 * NPY_PI * ty[i]);
  }
  auto el = sun_elevation();
  for (size_t i = 0; i < nk; ++i) sun[i] = 1.0 / std::tan(el[i]);
  reg["trend"] = ty;
  reg["setup"] = w;
  reg["cos"] = cs;
  reg["sin"] = sn;
  reg["sun"] = sun;
  delta0 = zero_drift_offset(fE, fphi);
  use = cfg.regressors;
}

std::vector<double> Site::sun_elevation() const {
  const size_t n = nt();
  std::vector<double> o(n);
  const double lat = radians(cfg.lat);
  for (size_t i = 0; i < n; ++i) {
    const double doy = double(t[i] - year_start(t[i])) / 24.0;
    const double hour = double(t[i] - day_start(t[i]));
    const double dec = radians(-23.44) * std::cos(2 * NPY_PI * (doy + 10.0) / 365.25);
    const double ha = radians(15.0 * (hour + cfg.lon / 15.0 - 12.0));
    o[i] = std::asin(std::sin(lat) * std::sin(dec) + std::cos(lat) * std::cos(dec) * std::cos(ha));
  }
  return o;
}

std::vector<double> Site::theta(const std::vector<double>& x) const {
  if (x.size() == 5) return x;
  std::vector<double> o = x;
  o.push_back(delta0);
  return o;
}

Mat2 Site::run(const std::vector<double>& th, const std::optional<Shelter>& shelter, bool full) const {
  const double a = th[0], ce = th[1], ca = th[2], kap = th[3], dl = th[4];
  std::vector<double> phi(phi0.size());
  const double rd = radians(dl);
  for (size_t i = 0; i < phi.size(); ++i) phi[i] = phi0[i] + rd;
  const size_t nst = E.size();
  std::vector<double> Barr(nst + 1, 0.0), S0(N, 0.0);
  Coefs c{DC, kap, a, B_EQ, ce, ca};
  Nd<double> o;
  if (!shelter) {
    o = solve_single(S0, E, phi, Barr, DTF, dy, c, 0.4, EVERY);
  } else {
    const double tb = 0.02;
    o = solve_single_sh(S0, E, phi, Barr, DTF, dy, c, 0.4, EVERY, shelter->ell, tb, 1, std::sqrt(2.0) * shelter->k21 / tb);
  }
  const size_t r0 = nspin / EVERY, nr = o.dim(0) - r0;
  if (full) {
    Mat2 f({nr, (size_t)N});
    std::copy(o.row(r0), o.row(r0) + nr * N, f.data());
    return f;
  }
  Mat2 S({nt(), (size_t)N});
  for (size_t i = 0; i < nt(); ++i) {
    const int64_t k = std::clamp<int64_t>(idx[i], 0, (int64_t)nr - 1);
    std::copy(o.row(r0 + k), o.row(r0 + k) + N, S.row(i));
  }
  return S;
}

Linear Site::linear(const Mat2& S, const std::vector<uint8_t>& mask, const std::vector<double>* weights) const {
  return linear_use(S, mask, use, weights);
}

Linear Site::linear_use(const Mat2& S, const std::vector<uint8_t>& mask, const std::vector<std::string>& use_,
                        const std::vector<double>* weights) const {
  const size_t n = nt();
  std::vector<double> wk(n);
  for (size_t i = 0; i < n; ++i) wk[i] = weights ? (*weights)[i] * double(mask[i] ? 1.0 : 0.0) : (mask[i] ? 1.0 : 0.0);
  Mat2 W({n, (size_t)N});
  for (size_t i = 0; i < n; ++i)
    for (int j = 0; j < N; ++j) W(i, j) = std::isfinite(obs(i, j)) ? wk[i] : 0.0;
  // column sums (numpy reduces axis 0 sequentially)
  auto colsum = [&](auto&& val) {
    std::vector<double> c(N);
    for (int j = 0; j < N; ++j) c[j] = val(0, j);
    for (size_t i = 1; i < n; ++i)
      for (int j = 0; j < N; ++j) c[j] += val(i, j);
    return c;
  };
  std::vector<double> nn = colsum([&](size_t i, int j) { return W(i, j); });
  for (auto& x : nn) x = std::max(x, 1e-12);
  // r = dm(obs - S)
  Mat2 X0({n, (size_t)N});
  for (size_t i = 0; i < n; ++i)
    for (int j = 0; j < N; ++j) X0(i, j) = obs(i, j) - S(i, j);
  auto dm = [&](const Mat2& X) {
    std::vector<double> m = colsum([&](size_t i, int j) { return W(i, j) * (W(i, j) > 0 ? X(i, j) : 0.0); });
    Mat2 o({n, (size_t)N});
    for (size_t i = 0; i < n; ++i)
      for (int j = 0; j < N; ++j) o(i, j) = X(i, j) - m[j] / nn[j];
    return o;
  };
  Linear out;
  std::vector<double> beta(use_.size(), 0.0);
  if (!use_.empty()) {
    Mat2 r = dm(X0);
    std::vector<size_t> okidx;
    for (size_t q = 0; q < W.size(); ++q)
      if (W.v[q] > 0) okidx.push_back(q);
    const size_t m = okidx.size(), p = use_.size();
    std::vector<double> sw(m), A(m * p), y(m);
    for (size_t q = 0; q < m; ++q) sw[q] = std::sqrt(W.v[okidx[q]]);
    for (size_t k = 0; k < p; ++k) {
      const auto& rk = reg.at(use_[k]);
      Mat2 R({n, (size_t)N});
      for (size_t i = 0; i < n; ++i)
        for (int j = 0; j < N; ++j) R(i, j) = rk[i];
      Mat2 Rd = dm(R);
      for (size_t q = 0; q < m; ++q) A[q * p + k] = Rd.v[okidx[q]] * sw[q];
    }
    for (size_t q = 0; q < m; ++q) y[q] = r.v[okidx[q]] * sw[q];
    beta = lstsq(A, y, m, p);
  }
  for (size_t k = 0; k < use_.size(); ++k) out.beta.emplace_back(use_[k], beta[k]);
  std::vector<double> lin = lin_series(out);
  out.off = colsum([&](size_t i, int j) { return W(i, j) * (W(i, j) > 0 ? (X0(i, j) - lin[i]) : 0.0); });
  for (int j = 0; j < N; ++j) out.off[j] /= nn[j];
  return out;
}

std::vector<double> Site::lin_series(const Linear& lin) const {
  std::vector<double> o(nt(), 0.0);
  bool first = true;
  for (auto& [k, b] : lin.beta) {
    const auto& r = reg.at(k);
    for (size_t i = 0; i < nt(); ++i) o[i] = first ? b * r[i] : o[i] + b * r[i];
    first = false;
  }
  return o;
}

Mat2 Site::predict(const Mat2& S, const Linear& lin) const {
  Mat2 P({nt(), (size_t)N});
  std::vector<double> l = lin_series(lin);
  const bool has = !lin.beta.empty();
  for (size_t i = 0; i < nt(); ++i)
    for (int j = 0; j < N; ++j) P(i, j) = has ? (S(i, j) + lin.off[j]) + l[i] : S(i, j) + lin.off[j];
  return P;
}

double Site::cost(const std::vector<double>& x, const std::optional<Shelter>& shelter, const std::vector<uint8_t>* mask,
                  double huber, const std::vector<double>* weights) const {
  const std::vector<uint8_t>& mk = mask ? *mask : m_cal;
  std::vector<double> th = theta(x);
  for (int k = 0; k < 5; ++k)
    if (th[k] < LO[k] || th[k] > HI[k]) return 1e9;
  Mat2 S = run(th, shelter);
  for (double v : S.v)
    if (!std::isfinite(v)) return 1e9;
  Mat2 P = predict(S, linear(S, mk, weights));
  const size_t n = nt();
  std::vector<double> Wq(n * N), Wv(n * N);
  for (size_t i = 0; i < n; ++i) {
    const double wk = weights ? (*weights)[i] * (mk[i] ? 1.0 : 0.0) : (mk[i] ? 1.0 : 0.0);
    for (int j = 0; j < N; ++j) {
      double r = obs(i, j) - P(i, j);
      const double Wij = std::isfinite(r) ? wk : 0.0;
      r = Wij > 0 ? r : 0.0;
      const double a = std::abs(r);
      const double q = a < huber ? 0.5 * r * r : huber * (a - 0.5 * huber);
      Wq[i * N + j] = Wij * q;
      Wv[i * N + j] = Wij;
    }
  }
  return np_sum(Wq) / np_sum(Wv);
}

double Site::rmse(const Mat2& pred, const std::vector<uint8_t>& mask) const {
  std::vector<double> v;
  for (size_t i = 0; i < nt(); ++i) {
    if (!mask[i]) continue;
    for (int j = 0; j < N; ++j) {
      const double d = obs(i, j) - pred(i, j);
      v.push_back(d * d);
    }
  }
  return std::sqrt(nanmean_flat(v));
}

std::pair<std::vector<double>, std::vector<double>> Site::modes(const Mat2& X, const std::vector<double>* off) const {
  const size_t n = X.dim(0);
  const double smean = np_mean(s);
  std::vector<double> sc(N);
  for (int j = 0; j < N; ++j) sc[j] = (s[j] - smean) / L;
  std::vector<double> A(n, NaN), R(n, NaN);
  for (size_t k = 0; k < n; ++k) {
    std::vector<double> xs, ys;
    for (int j = 0; j < N; ++j) {
      const double v = off ? X(k, j) - (*off)[j] : X(k, j);
      if (std::isfinite(obs(k, j)) && std::isfinite(v)) {
        xs.push_back(sc[j]);
        ys.push_back(v);
      }
    }
    if (xs.size() >= 20) {
      auto p = polyfit_line(xs, ys);
      A[k] = p.second;
      R[k] = p.first;
    }
  }
  return {A, R};
}

// ---------------------------------------------------------------- numpy's ziggurat normal
#include "ziggurat_tables.inc"

double np_standard_normal(Pcg64& rng) {
  const double nor_r = 3.6541528853610087963519472518;
  const double nor_inv_r = 0.27366123732975827203338247596;
  for (;;) {
    uint64_t r = rng.next64();
    const int idx = int(r & 0xff);
    r >>= 8;
    const int sign = int(r & 0x1);
    const uint64_t rabs = (r >> 1) & 0x000fffffffffffffULL;
    double x = double(rabs) * ZIG_WI[idx];
    if (sign & 0x1) x = -x;
    if (rabs < ZIG_KI[idx]) return x;
    if (idx == 0) {
      for (;;) {
        const double xx = -nor_inv_r * std::log1p(-rng.random());
        const double yy = -std::log1p(-rng.random());
        if (yy + yy > xx * xx) return ((rabs >> 8) & 0x1) ? -(nor_r + xx) : nor_r + xx;
      }
    } else {
      if (((ZIG_FI[idx - 1] - ZIG_FI[idx]) * rng.random() + ZIG_FI[idx]) < std::exp(-0.5 * x * x)) return x;
    }
  }
}

}  // namespace coast::cal

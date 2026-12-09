#include "coast/projection/common.hpp"

#include <charconv>
#include <cstring>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>

#include <tbb/parallel_for.h>

#include "coast/paths.hpp"

namespace coast::proj {

std::string root() { return project_root(); }
std::string pdir() { return root() + "/projection"; }
std::string outdir() { return pdir() + "/out"; }

// ------------------------------------------------------------------ numpy semantics
float pw_f32(const float* a, size_t n) {
  if (n < 8) {
    float res = -0.0f;
    for (size_t i = 0; i < n; ++i) res += a[i];
    return res;
  } else if (n <= 128) {
    float r[8];
    for (int j = 0; j < 8; ++j) r[j] = a[j];
    size_t i;
    for (i = 8; i < n - (n % 8); i += 8)
      for (int j = 0; j < 8; ++j) r[j] += a[i + j];
    float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) res += a[i];
    return res;
  }
  size_t n2 = n / 2;
  n2 -= n2 % 8;
  return pw_f32(a, n2) + pw_f32(a + n2, n - n2);
}

float std_f32(const float* a, size_t n) {
  const float mu = pw_f32(a, n) / float(n);
  std::vector<float> d(n);
  for (size_t i = 0; i < n; ++i) {
    const float x = a[i] - mu;
    d[i] = x * x;
  }
  return std::sqrt(pw_f32(d.data(), n) / float(n));
}

std::vector<float> mean_lead_f32(const float* a, size_t R, size_t N) {
  std::vector<float> s(N, 0.0f);
  for (size_t r = 0; r < R; ++r)
    for (size_t i = 0; i < N; ++i) s[i] += a[r * N + i];
  for (auto& x : s) x /= float(R);
  return s;
}

std::vector<float> std_lead_f32(const float* a, size_t R, size_t N) {
  auto mu = mean_lead_f32(a, R, N);
  std::vector<float> s(N, 0.0f);
  for (size_t r = 0; r < R; ++r)
    for (size_t i = 0; i < N; ++i) {
      const float x = a[r * N + i] - mu[i];
      s[i] += x * x;
    }
  for (auto& x : s) x = std::sqrt(x / float(R));
  return s;
}

std::vector<float> mean_last_f32(const float* a, size_t R, size_t N) {
  std::vector<float> o(R);
  for (size_t r = 0; r < R; ++r) o[r] = pw_f32(a + r * N, N) / float(N);
  return o;
}

float median_f32(std::vector<float> v) {
  const size_t n = v.size();
  std::sort(v.begin(), v.end());
  if (n % 2) return v[n / 2];
  float s = -0.0f;
  s += v[n / 2 - 1];
  s += v[n / 2];
  return s / 2.0f;
}

float quantile_f32(std::vector<float> v, double q) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  const double idx = q * double(n - 1);
  const size_t lo = size_t(std::floor(idx));
  if (lo >= n - 1) return v[n - 1];
  const float g = float(idx - double(lo));
  const float a = v[lo], b = v[lo + 1];
  const float d = b - a;
  return g >= 0.5f ? b - d * (1.0f - g) : a + d * g;
}

double np_nanmean(const std::vector<double>& v) {
  std::vector<double> z(v.size());
  size_t c = 0;
  for (size_t i = 0; i < v.size(); ++i) {
    if (std::isnan(v[i])) z[i] = 0.0;
    else { z[i] = v[i]; ++c; }
  }
  if (c == 0) return std::nan("");
  return pairwise_sum(z.data(), z.size()) / double(c);
}
double nanmax(const std::vector<double>& v) { return v[nanargmax(v)]; }
size_t nanargmax(const std::vector<double>& v) {
  size_t k = v.size();
  for (size_t i = 0; i < v.size(); ++i)
    if (!std::isnan(v[i]) && (k == v.size() || v[i] > v[k])) k = i;
  return k;
}
double np_median(std::vector<double> v) {
  const size_t n = v.size();
  std::sort(v.begin(), v.end());
  if (n % 2) return v[n / 2];
  double s = -0.0;
  s += v[n / 2 - 1];
  s += v[n / 2];
  return s / 2.0;
}
double np_interp(double x, const std::vector<double>& xp, const std::vector<double>& fp) {
  const size_t n = xp.size();
  if (x <= xp[0]) return fp[0];
  if (x >= xp[n - 1]) return fp[n - 1];
  const size_t j = std::upper_bound(xp.begin(), xp.end(), x) - xp.begin() - 1;
  if (xp[j] == x) return fp[j];
  const double slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
  return std::fma(slope, x - xp[j], fp[j]);  // numpy is compiled with contraction to fused multiply-add
}
std::vector<double> np_linspace(double a, double b, size_t n) {
  std::vector<double> v(n);
  if (n == 1) { v[0] = a; return v; }
  const double step = (b - a) / double(n - 1);
  for (size_t i = 0; i < n; ++i) v[i] = double(i) * step + a;
  v[n - 1] = b;
  return v;
}

std::string ascii_escape(const std::string& s) {
  std::string o;
  o.reserve(s.size());
  for (size_t i = 0; i < s.size();) {
    unsigned char c = s[i];
    if (c < 0x80) { o += char(c); ++i; continue; }
    uint32_t cp;
    int len;
    if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; len = 2; }
    else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; len = 3; }
    else { cp = c & 0x07; len = 4; }
    for (int k = 1; k < len; ++k) cp = (cp << 6) | (uint32_t(s[i + k]) & 0x3F);
    i += len;
    char b[16];
    if (cp >= 0x10000) {
      cp -= 0x10000;
      std::snprintf(b, sizeof b, "\\u%04x\\u%04x", 0xD800 + (cp >> 10), 0xDC00 + (cp & 0x3FF));
    } else {
      std::snprintf(b, sizeof b, "\\u%04x", cp);
    }
    o += b;
  }
  return o;
}

std::string py_repr(double x) {
  if (!std::isfinite(x)) return repr(x);
  char buf[64];
  auto r = std::to_chars(buf, buf + sizeof(buf), x, std::chars_format::scientific);  // shortest round trip, d.ddde+XX
  std::string s(buf, r.ptr);
  const size_t e = s.find('e');
  const int ex = std::atoi(s.c_str() + e + 1);
  std::string mant = s.substr(0, e);
  if (ex < -4 || ex >= 16) return repr(x);
  const bool neg = mant[0] == '-';
  if (neg) mant = mant.substr(1);
  std::string dig;
  for (char c : mant)
    if (c != '.') dig += c;
  std::string out;
  if (ex < 0) {
    out = "0." + std::string(size_t(-ex - 1), '0') + dig;
  } else if (size_t(ex) + 1 >= dig.size()) {
    out = dig + std::string(size_t(ex) + 1 - dig.size(), '0') + ".0";
  } else {
    out = dig.substr(0, size_t(ex) + 1) + "." + dig.substr(size_t(ex) + 1);
  }
  return neg ? "-" + out : out;
}

std::string fix_numbers(const std::string& s) {
  std::string o;
  o.reserve(s.size());
  bool in_str = false;
  for (size_t i = 0; i < s.size(); ++i) {
    const char c = s[i];
    if (in_str) {
      o += c;
      if (c == '\\') o += s[++i];
      else if (c == '"') in_str = false;
      continue;
    }
    if (c == '"') { in_str = true; o += c; continue; }
    if (c == '-' || (c >= '0' && c <= '9')) {
      size_t j = i;
      while (j < s.size() && std::strchr("0123456789+-.eE", s[j])) ++j;
      std::string tok = s.substr(i, j - i);
      if (tok.find_first_of("eE") != std::string::npos) tok = py_repr(std::strtod(tok.c_str(), nullptr));
      o += tok;
      i = j - 1;
      continue;
    }
    o += c;
  }
  return o;
}

void save_json(const Json& j, const std::string& path, bool ensure_ascii) {
  std::string s = fix_numbers(j.dump(1));
  if (ensure_ascii) s = ascii_escape(s);
  std::ofstream f(path);
  if (!f) throw std::runtime_error("cannot write " + path);
  f << s;
}

// ------------------------------------------------------------------ wave years
WaveYears cut_years(const ModelForcing& f, double delta_rad) {
  WaveYears w;
  const int64_t t0 = parse_hours("1984-07-01T00");
  size_t i0 = 0;
  while (i0 < f.time.size() && f.time[i0] < t0) ++i0;
  if (i0 == f.time.size()) i0 = 0;  // np.argmax of all False
  w.i0 = int(i0);
  w.nwy = int((f.time.size() - i0) / STEPS);
  w.Ey = Nd<double>({size_t(w.nwy), size_t(STEPS)});
  w.Py = Nd<double>({size_t(w.nwy), size_t(STEPS)});
  for (size_t k = 0; k < size_t(w.nwy) * STEPS; ++k) {
    w.Ey.v[k] = f.E[i0 + k];
    w.Py.v[k] = f.phi[i0 + k] + delta_rad;
  }
  return w;
}

Nd<int64_t> draw_order(Pcg64& rng, size_t M, size_t ny, int64_t nwy) {
  Nd<int64_t> o({M, ny});
  for (auto& x : o.v) x = rng.integers(0, nwy);
  return o;
}

double zero_drift(const std::vector<double>& E, const std::vector<double>& phi, double lim, int n, int stride) {
  const size_t m = E.size();
  std::vector<double> q(m);
  for (size_t i = 0; i < m; ++i) q[i] = std::pow(E[i], 1.25);
  const auto deg = np_linspace(-lim, lim, size_t(n));
  const int nk = (n + stride - 1) / stride;
  std::vector<double> val(nk);
  tbb::parallel_for(0, nk, [&](int k) {
    std::vector<double> tmp(m);
    const double d = radians(deg[size_t(k) * stride]);
    for (size_t i = 0; i < m; ++i) tmp[i] = q[i] * std::sin(2 * (phi[i] + d));
    val[k] = std::abs(pairwise_sum(tmp.data(), m));
  });
  int best = 0;
  for (int k = 1; k < nk; ++k)
    if (val[k] < val[best]) best = k;
  return radians(deg[size_t(best) * stride]);
}

// ------------------------------------------------------------------ Mangsang
Mangsang::Mangsang() {
  const std::string cal = root() + "/calibration";
  Json T = Json::load(cal + "/out_mangsang/transects.json");
  auto s = T.at("s").nums();
  N = int(s.size());
  dy = s[1] - s[0];
  L = N * dy;
  az = T.at("normal_azimuth_deg").num();
  // COAST_CALIBRATION_BASE may point to another copy of calibration_base.json (e.g. the archived reference)
  const char* cb = std::getenv("COAST_CALIBRATION_BASE");
  const std::string base = cb ? std::string(cb) : cal + "/out_mangsang/calibration_base.json";
  theta = Json::load(base).at("theta");
  std::fprintf(stderr, "calibration: %s (kappa %s)\n", base.c_str(), repr(theta.at("kappa").num()).c_str());
  rec = read_wave_csv(cal + "/data/waves_era5.csv");
  f = load_forcing(rec, az, DTF);
  delta0 = zero_drift_offset(f.E, f.phi);
  wy = cut_years(f, radians(delta0));
  const double a = theta.at("a").num(), ce = theta.at("c_ero").num(), ca = theta.at("c_acc").num();
  sets = {{"calibrated", a, ce, ca, theta.at("kappa").num()},
          {"rotation", a, ce, ca, 0.05 * 25780.0},
          {"idealised", -0.009, -0.2, -0.13, 5000.0}};
}

Nd<int64_t> Mangsang::order(size_t M) const {
  Pcg64 rng(20261207);
  return draw_order(rng, M, SPIN + NYEARS, wy.nwy);
}

const Nd<double>& Mangsang::tip_angle(double depth) {
  const double key = std::round(depth * 1000.0) / 1000.0;
  std::lock_guard<std::mutex> lk(mu_);
  auto it = th_.find(key);
  if (it != th_.end()) return it->second;
  auto th = depth_angle_series(rec, az, depth, delta0);
  Nd<double> o({size_t(wy.nwy), size_t(STEPS)});
  for (size_t k = 0; k < o.v.size(); ++k) o.v[k] = th[wy.i0 + k];
  return th_[key] = std::move(o);
}

// ------------------------------------------------------------------ sea level
// scipy.special.ndtri (cephes ndtri as compiled for scipy: clang contracts a*x+b to fused multiply-adds, written
// out here with std::fma so that the result is bitwise that of scipy under -ffp-contract=off)
namespace {
const double S2PI = 2.50662827463100050242E0;
const double P0[5] = {-5.99633501014107895267E1, 9.80010754185999661536E1, -5.66762857469070293439E1,
                      1.39312609387279679503E1, -1.23916583867381258016E0};
const double Q0[8] = {1.95448858338141759834E0, 4.67627912898881538453E0, 8.63602421390890590575E1,
                      -2.25462687854119370527E2, 2.00260212380060660359E2, -8.20372256168333339912E1,
                      1.59056225126211695515E1, -1.18331621121330003142E0};
const double P1[9] = {4.05544892305962419923E0, 3.15251094599893866154E1, 5.71628192246421288162E1,
                      4.40805073893200834700E1, 1.46849561928858024014E1, 2.18663306850790267539E0,
                      -1.40256079171354495875E-1, -3.50424626827848203418E-2, -8.57456785154685413611E-4};
const double Q1[8] = {1.57799883256466749731E1, 4.53907635128879210584E1, 4.13172038254672030440E1,
                      1.50425385692907503408E1, 2.50464946208309415979E0, -1.42182922854787788574E-1,
                      -3.80806407691578277194E-2, -9.33259480895457427372E-4};
const double P2[9] = {3.23774891776946035970E0, 6.91522889068984211695E0, 3.93881025292474443415E0,
                      1.33303460815807542389E0, 2.01485389549179081538E-1, 1.23716634817820021358E-2,
                      3.01581553508235416007E-4, 2.65806974686737550832E-6, 6.23974539184983293730E-9};
const double Q2[8] = {6.02427039364742014255E0, 3.67983563856160859403E0, 1.37702099489081330271E0,
                      2.16236993594496635890E-1, 1.34204006088543189037E-2, 3.28014464682127739104E-4,
                      2.89247864745380683936E-6, 6.79019408009981274425E-9};
double polevl(double x, const double* c, int n) {
  double a = c[0];
  for (int i = 1; i <= n; ++i) a = std::fma(a, x, c[i]);
  return a;
}
double p1evl(double x, const double* c, int n) {
  double a = x + c[0];
  for (int i = 1; i < n; ++i) a = std::fma(a, x, c[i]);
  return a;
}
}  // namespace

double ndtri(double y0) {
  if (y0 == 0.0) return -HUGE_VAL;
  if (y0 == 1.0) return HUGE_VAL;
  if (!(y0 > 0.0 && y0 < 1.0)) return std::nan("");
  int code = 1;
  double y = y0;
  if (y > (1.0 - 0.13533528323661269189)) { y = 1.0 - y; code = 0; }
  if (y > 0.13533528323661269189) {
    y = y - 0.5;
    const double y2 = y * y;
    const double x = std::fma(y, y2 * polevl(y2, P0, 4) / p1evl(y2, Q0, 8), y);
    return x * S2PI;
  }
  double x = std::sqrt(-2.0 * std::log(y));
  const double x0 = x - std::log(x) / x;
  const double z = 1.0 / x;
  const double x1 = x < 8.0 ? z * polevl(z, P1, 8) / p1evl(z, Q1, 8) : z * polevl(z, P2, 8) / p1evl(z, Q2, 8);
  x = x0 - x1;
  return code != 0 ? -x : x;
}

// scipy.interpolate.PchipInterpolator, evaluated like scipy's PPoly (sum of c_k s^k with running powers of s,
// not Horner's scheme as coast::Pchip)
namespace {
int sgn(double x) { return (x > 0) - (x < 0); }
double edge(double h0, double h1, double m0, double m1) {
  double d = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
  if (sgn(d) != sgn(m0)) d = 0.0;
  else if (sgn(m0) != sgn(m1) && std::abs(d) > 3.0 * std::abs(m0)) d = 3.0 * m0;
  return d;
}
struct PchipS {
  std::vector<double> x, c0, c1, c2, c3;
  PchipS(const std::vector<double>& xx, const std::vector<double>& y) : x(xx) {
    const size_t n = x.size();
    std::vector<double> h(n - 1), m(n - 1), d(n);
    for (size_t k = 0; k + 1 < n; ++k) {
      h[k] = x[k + 1] - x[k];
      m[k] = (y[k + 1] - y[k]) / h[k];
    }
    for (size_t k = 1; k + 1 < n; ++k) {
      const double w1 = 2 * h[k] + h[k - 1], w2 = h[k] + 2 * h[k - 1];
      const bool cond = sgn(m[k]) != sgn(m[k - 1]) || m[k] == 0.0 || m[k - 1] == 0.0;
      d[k] = cond ? 0.0 : 1.0 / ((w1 / m[k - 1] + w2 / m[k]) / (w1 + w2));
    }
    d[0] = edge(h[0], h[1], m[0], m[1]);
    d[n - 1] = edge(h[n - 2], h[n - 3], m[n - 2], m[n - 3]);
    c0.resize(n - 1); c1.resize(n - 1); c2.resize(n - 1); c3.resize(n - 1);
    for (size_t k = 0; k + 1 < n; ++k) {
      const double slope = (y[k + 1] - y[k]) / h[k];
      const double t = (d[k] + d[k + 1] - 2 * slope) / h[k];
      c0[k] = t / h[k];
      c1[k] = (slope - d[k]) / h[k] - t;
      c2[k] = d[k];
      c3[k] = y[k];
    }
  }
  double operator()(double t) const {
    const size_t n = x.size();
    size_t k;
    if (t < x[0]) k = 0;
    else {
      k = std::upper_bound(x.begin(), x.end(), t) - x.begin() - 1;
      if (k > n - 2) k = n - 2;
    }
    const double s = t - x[k];
    double res = 0.0, z = 1.0;
    res = res + c3[k] * z;
    z *= s;
    res = res + c2[k] * z;
    z *= s;
    res = res + c1[k] * z;
    z *= s;
    res = res + c0[k] * z;
    return res;
  }
};
}  // namespace

SeaLevel::SeaLevel() : cl_(pdir() + "/data/ar6") {}
Nd<double> SeaLevel::rise(const std::string& station, const std::string& scenario, const std::vector<double>& years,
                          const std::vector<double>& u, double base) {
  // climate.rise with scipy's norm.ppf (Climate::rise of the core uses AS241, ~4e-16 away)
  std::unique_lock<std::mutex> lk(mu_);
  const Climate::Table& t = cl_.table(station, scenario);
  lk.unlock();
  static const std::vector<double> ZQ = {ndtri(0.05), ndtri(0.17), ndtri(0.50), ndtri(0.83), ndtri(0.95)};
  const size_t ny = t.year.size();
  Nd<double> out({u.size(), years.size()});
  for (size_t r = 0; r < u.size(); ++r) {
    const double z = ndtri(std::clamp(u[r], 0.01, 0.99));
    std::vector<double> hz(ny);
    for (size_t k = 0; k < ny; ++k) {
      std::vector<double> col = {t.h[0][k], t.h[1][k], t.h[2][k], t.h[3][k], t.h[4][k]};
      if (z < ZQ[0]) hz[k] = col[0] + (z - ZQ[0]) * (col[1] - col[0]) / (ZQ[1] - ZQ[0]);
      else if (z > ZQ[4]) hz[k] = col[4] + (z - ZQ[4]) * (col[4] - col[3]) / (ZQ[4] - ZQ[3]);
      else hz[k] = np_interp(z, ZQ, col);
    }
    PchipS f(t.year, hz);
    const double f0 = f(base);
    for (size_t k = 0; k < years.size(); ++k) out(r, k) = f(years[k]) - f0;
  }
  return out;
}
SeaLevel& sea_level() {
  static SeaLevel s;
  return s;
}

std::vector<double> years_mid() {
  std::vector<double> y(NYEARS);
  for (int k = 0; k < NYEARS; ++k) y[k] = double(Y0 + k) + 0.5;
  return y;
}

// ------------------------------------------------------------------ vuln
Vuln::Vuln() {
  width_json = Json::load(outdir() + "/width_mangsang.json");
  W0 = width_json.at("width").nums();
  S = width_json.at("s").nums();
  N = int(W0.size());
  valid.assign(N, 0);
  const int EDGE = 3;
  for (int i = EDGE; i < N - EDGE; ++i) valid[i] = W0[i] > 0;
}

const Nd<float>& Vuln::ens(const std::string& name) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = ens_.find(name);
  if (it != ens_.end()) return it->second;
  auto z = load_npz(outdir() + "/ens_" + name + ".npz");
  return ens_[name] = Nd<float>::from(z.at("smin"));
}

Nd<int16_t> Vuln::first_loss(const Nd<float>& smin, const LossOpt& o) const {
  const size_t M = smin.dim(0), Y = smin.dim(1), n = smin.dim(2);
  std::vector<double> uu(M);
  if (o.u) std::fill(uu.begin(), uu.end(), *o.u);
  else {
    Pcg64 rng(o.seed);
    for (auto& x : uu) x = rng.uniform();
  }
  Nd<double> B = sea_level().rise(o.station, o.scenario, years_mid(), uu);
  for (auto& x : B.v) x = o.F * x;
  const std::vector<double>& w0 = o.w0 ? *o.w0 : W0;
  Nd<int16_t> first({M, n});
  const bool ex2 = o.extra && o.extra->shape.size() == 2;
  tbb::parallel_for(size_t(0), M, [&](size_t m) {
    for (size_t i = 0; i < n; ++i) {
      int16_t f = int16_t(Y);
      for (size_t k = 0; k < Y; ++k) {
        double w = w0[i] + (o.waves ? double(smin(m, k, i)) : 0.0);
        w = w - B(m, k);
        if (o.extra) w = w + (ex2 ? (*o.extra)(k, i) : (*o.extra)(i));
        if (w < o.Wc) { f = int16_t(k); break; }
      }
      first(m, i) = f;
    }
  });
  return first;
}

Summary Vuln::summary(const Nd<int16_t>& first) const {
  const size_t M = first.dim(0), n = first.dim(1);
  std::vector<size_t> vi;
  for (size_t i = 0; i < n; ++i)
    if (valid[i]) vi.push_back(i);
  Summary s;
  const size_t nv = vi.size();
  s.nv = nv;
  s.P.assign(size_t(NYEARS) * nv, 0.0);
  std::vector<int> fa(M, NYEARS);
  for (size_t m = 0; m < M; ++m)
    for (size_t j = 0; j < nv; ++j) {
      const int f = first(m, vi[j]);
      fa[m] = std::min(fa[m], f);
      for (int k = f; k < NYEARS; ++k) s.P[k * nv + j] += 1.0;
    }
  for (auto& x : s.P) x = x / double(M);
  const int ys[3] = {2050, 2070, 2100};
  for (int q = 0; q < 3; ++q) {
    const int k = ys[q] - Y0;
    const double* row = &s.P[k * nv];
    s.frac[q] = pairwise_sum(row, nv) / double(nv);
    size_t c = 0;
    for (size_t m = 0; m < M; ++m) c += fa[m] <= k;
    s.any[q] = double(c) / double(M);
    s.n10[q] = s.n50[q] = 0;
    for (size_t j = 0; j < nv; ++j) {
      s.n10[q] += row[j] >= 0.10;
      s.n50[q] += row[j] >= 0.50;
    }
  }
  const double med = np_median(std::vector<double>(fa.begin(), fa.end()));
  s.any_median_year = med < NYEARS ? double(Y0 + int(med)) : std::nan("");
  s.t50.assign(nv, std::nan(""));
  s.t10.assign(nv, std::nan(""));
  for (size_t j = 0; j < nv; ++j) {
    for (int k = 0; k < NYEARS; ++k)
      if (s.P[k * nv + j] >= 0.5) { s.t50[j] = Y0 + k; break; }
    for (int k = 0; k < NYEARS; ++k)
      if (s.P[k * nv + j] >= 0.1) { s.t10[j] = Y0 + k; break; }
  }
  return s;
}

double Summary::get(const std::string& k) const {
  const int ys[3] = {2050, 2070, 2100};
  for (int q = 0; q < 3; ++q) {
    const std::string y = std::to_string(ys[q]);
    if (k == "frac_" + y) return frac[q];
    if (k == "any_" + y) return any[q];
    if (k == "n10_" + y) return double(n10[q]);
    if (k == "n50_" + y) return double(n50[q]);
  }
  if (k == "any_median_year") return any_median_year;
  throw std::runtime_error("summary key " + k);
}

Json Summary::pick(const std::vector<std::string>& keys) const {
  Json o = Json::object();
  for (auto& k : keys) {
    if (k.rfind("n10_", 0) == 0 || k.rfind("n50_", 0) == 0) o[k] = Json((long long)get(k));
    else o[k] = Json(get(k));
  }
  return o;
}

Json Summary::scalars() const {
  return pick({"frac_2050", "any_2050", "n10_2050", "n50_2050", "frac_2070", "any_2070", "n10_2070", "n50_2070",
               "frac_2100", "any_2100", "n10_2100", "n50_2100", "any_median_year"});
}

std::vector<double> Summary::last_row_full(const std::vector<char>& valid) const {
  std::vector<double> o(valid.size(), std::nan(""));
  size_t j = 0;
  for (size_t i = 0; i < valid.size(); ++i)
    if (valid[i]) o[i] = P[(NYEARS - 1) * nv + j++];
  return o;
}

// ------------------------------------------------------------------ measures
double diffusivity(double kappa) {
  const std::string cal = root() + "/calibration";
  Json T = Json::load(cal + "/out_mangsang/transects.json");
  static std::mutex mu;
  static std::map<double, ModelForcing> cache;
  const double az = T.at("normal_azimuth_deg").num();
  std::lock_guard<std::mutex> lk(mu);
  if (!cache.count(az)) cache[az] = load_forcing(cal + "/data/waves_era5.csv", az, 3.0);
  const auto& f = cache[az];
  std::vector<double> v(f.E.size());
  for (size_t i = 0; i < v.size(); ++i) v[i] = std::pow(f.E[i], 1.25) * std::cos(2.0 * f.phi[i]);
  const double m = pairwise_sum(v.data(), v.size()) / double(v.size());
  return 2.0 * kappa * m / 8.0 * 8766.0;
}

double xs_relax_rate(double a, double c) {
  const std::string cal = root() + "/calibration";
  Json T = Json::load(cal + "/out_mangsang/transects.json");
  const auto f = load_forcing(cal + "/data/waves_era5.csv", T.at("normal_azimuth_deg").num(), 3.0);
  std::vector<double> v(f.E.size());
  for (size_t i = 0; i < v.size(); ++i) v[i] = std::sqrt(f.E[i]);
  return a * c * pairwise_sum(v.data(), v.size()) / double(v.size()) * 8766.0;
}

Nd<double> nourishment(int N, const std::vector<char>& zone, double X, int start, int every, double D, double decay,
                       double when) {
  const double L = N * 50.0;
  std::vector<double> y(N);
  for (int k = 0; k < N; ++k) y[k] = (k + 0.5) / N;
  Nd<double> modes({size_t(N), size_t(N)});
  for (int j = 0; j < N; ++j) {
    const double pj = NPI * j;
    for (int i = 0; i < N; ++i) modes(j, i) = std::cos(pj * y[i]);
  }
  std::vector<double> coef(N), lam(N), tmp(N);
  for (int j = 0; j < N; ++j) {
    for (int i = 0; i < N; ++i) tmp[i] = modes(j, i) * double(zone[i] ? 1.0 : 0.0);
    const double nrm = j == 0 ? 1.0 / N : 2.0 / N;
    coef[j] = pairwise_sum(tmp.data(), N) * nrm * X;
    const double x = NPI * j / L;
    lam[j] = D * (x * x);
  }
  Nd<double> out({size_t(NYEARS), size_t(N)}, 0.0);
  std::vector<int> t0s;
  if (every) for (int t = start; t < 2101; t += every) t0s.push_back(t);
  else t0s.push_back(start);
  std::vector<double> c(N);
  for (int t0 : t0s)
    for (int k = 0; k < NYEARS; ++k) {
      const double age = (double(Y0 + k) + when) - t0;
      if (!(age > 0)) continue;
      for (int j = 0; j < N; ++j) c[j] = coef[j] * std::exp(-(lam[j] + decay) * age);
      for (int i = 0; i < N; ++i) {
        double s = 0.0;
        for (int j = 0; j < N; ++j) s += c[j] * modes(j, i);
        out(k, i) += s;
      }
    }
  return out;
}

}  // namespace coast::proj

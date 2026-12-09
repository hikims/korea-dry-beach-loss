#include "coast/waves.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <stdexcept>

#include "coast/stats.hpp"

namespace coast {

namespace {
constexpr double NPY_PI = 3.141592653589793238462643383279502884;
constexpr double GAMMA = 0.78;
double radians(double x) { return x * (NPY_PI / 180.0); }
double degrees(double x) { return x * (180.0 / NPY_PI); }
double parse_double(const char* b, const char* e) {
  while (b < e && *b == ' ') ++b;
  if (b == e) return std::nan("");
  double x;
  auto r = std::from_chars(b, e, x);
  if (r.ec != std::errc()) return std::nan("");
  return x;
}
}  // namespace

int64_t days_from_civil(int64_t y, unsigned m, unsigned d) {
  y -= m <= 2;
  const int64_t era = (y >= 0 ? y : y - 399) / 400;
  const unsigned yoe = unsigned(y - era * 400);
  const unsigned doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
  const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
  return era * 146097 + int64_t(doe) - 719468;
}

void civil_from_days(int64_t z, int& y, unsigned& m, unsigned& d) {
  z += 719468;
  const int64_t era = (z >= 0 ? z : z - 146096) / 146097;
  const unsigned doe = unsigned(z - era * 146097);
  const unsigned yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
  const int64_t yy = int64_t(yoe) + era * 400;
  const unsigned doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  const unsigned mp = (5 * doy + 2) / 153;
  d = doy - (153 * mp + 2) / 5 + 1;
  m = mp < 10 ? mp + 3 : mp - 9;
  y = int(yy + (m <= 2));
}

int64_t parse_hours(const std::string& s) {
  int y = std::stoi(s.substr(0, 4));
  unsigned mo = std::stoul(s.substr(5, 2)), d = std::stoul(s.substr(8, 2));
  int64_t h = 0;
  if (s.size() >= 13) h = std::stoi(s.substr(11, 2));
  return days_from_civil(y, mo, d) * 24 + h;
}

WaveRecord read_wave_csv(const std::string& csv, int64_t start_hour) {
  std::ifstream f(csv);
  if (!f) throw std::runtime_error("cannot open " + csv);
  std::string line;
  std::getline(f, line);
  // columns: time,wave_height,wave_direction,wave_period,wave_peak_period
  std::vector<std::string> cols;
  {
    size_t a = 0;
    while (true) {
      size_t b = line.find(',', a);
      std::string c = line.substr(a, b == std::string::npos ? std::string::npos : b - a);
      while (!c.empty() && (c.back() == '\r' || c.back() == ' ')) c.pop_back();
      cols.push_back(c);
      if (b == std::string::npos) break;
      a = b + 1;
    }
  }
  auto idx = [&](const std::string& n) {
    for (size_t i = 0; i < cols.size(); ++i)
      if (cols[i] == n) return (int)i;
    throw std::runtime_error("column missing in " + csv + ": " + n);
  };
  const int it = idx("time"), ih = idx("wave_height"), id = idx("wave_direction"), ip = idx("wave_period"),
            ipp = idx("wave_peak_period");
  WaveRecord w;
  std::vector<const char*> fb(cols.size()), fe(cols.size());
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    if (line.back() == '\r') line.pop_back();
    const char* p = line.data();
    const char* end = p + line.size();
    size_t k = 0;
    const char* a = p;
    for (const char* q = p; q <= end; ++q) {
      if (q == end || *q == ',') {
        if (k < cols.size()) { fb[k] = a; fe[k] = q; }
        ++k;
        a = q + 1;
      }
    }
    int64_t t = parse_hours(std::string(fb[it], fe[it]));
    if (t < start_hour) continue;
    w.time.push_back(t);
    w.H0.push_back(parse_double(fb[ih], fe[ih]));
    w.dir.push_back(parse_double(fb[id], fe[id]));
    double tp = parse_double(fb[ipp], fe[ipp]);
    if (std::isnan(tp)) tp = parse_double(fb[ip], fe[ip]) * 1.2;
    w.T.push_back(tp);
  }
  return w;
}

double py_mod(double a, double b) {
  double mod = std::fmod(a, b);
  if (mod != 0.0) {
    if ((b < 0) != (mod < 0)) mod += b;
  } else {
    mod = std::copysign(0.0, b);
  }
  return mod;
}

void breaking(const double* H0, const double* T, const double* a0, size_t n, double* Hb, double* ab, int iters) {
  const double sgg = std::sqrt(G_ACC / GAMMA);
  const double lim = radians(89.0);
  for (size_t i = 0; i < n; ++i) {
    const double C0 = G_ACC * T[i] / (2 * NPY_PI);
    const bool ok = (std::abs(a0[i]) < lim) && (H0[i] > 0.01);
    const double ca0 = ok ? std::cos(a0[i]) : 1.0;
    double a = 0.0, h = 0.0;
    for (int k = 0; k < iters; ++k) {
      h = std::pow(H0[i] * H0[i] * 0.5 * C0 * ca0 / (sgg * std::cos(a)), 0.4);
      const double Cb = std::sqrt(G_ACC * h / GAMMA);
      a = std::asin(std::clamp(std::sin(a0[i]) * Cb / C0, -0.99, 0.99));
    }
    Hb[i] = ok ? h : 0.0;
    ab[i] = ok ? a : 0.0;
  }
}

ModelForcing load_forcing(const WaveRecord& w, double normal_az, double dtf) {
  const size_t n0 = w.H0.size();
  std::vector<double> a0(n0), Hb(n0), ab(n0), E(n0);
  for (size_t i = 0; i < n0; ++i) a0[i] = radians(py_mod(w.dir[i] - normal_az + 180.0, 360.0) - 180.0);
  breaking(w.H0.data(), w.T.data(), a0.data(), n0, Hb.data(), ab.data());
  for (size_t i = 0; i < n0; ++i) E[i] = Hb[i] * Hb[i] / 16.0;
  const size_t k = size_t(dtf);
  const size_t n = (n0 / k) * k, m = n / k;
  ModelForcing f;
  f.time.resize(m);
  f.E.resize(m);
  f.phi.resize(m);
  f.H0.resize(m);
  f.T.resize(m);
  std::vector<double> buf(k), buf2(k);
  for (size_t j = 0; j < m; ++j) {
    for (size_t q = 0; q < k; ++q) { buf[q] = E[j * k + q]; buf2[q] = E[j * k + q] * ab[j * k + q]; }
    const double es = np_sum(buf.data(), k), eas = np_sum(buf2.data(), k);
    f.E[j] = std::max(es / double(k), 1e-6);
    f.phi[j] = -eas / std::max(es, 1e-12);
    f.H0[j] = np_sum(&w.H0[j * k], k) / double(k);
    f.T[j] = np_sum(&w.T[j * k], k) / double(k);
    f.time[j] = w.time[j * k];
  }
  return f;
}

ModelForcing load_forcing(const std::string& csv, double normal_az, double dtf, int64_t start_hour) {
  return load_forcing(read_wave_csv(csv, start_hour), normal_az, dtf);
}

std::vector<double> depth_angle_series(const WaveRecord& w, double normal_az, double depth, double delta0) {
  const size_t n0 = w.H0.size();
  std::vector<double> a0(n0), Hb(n0), ab(n0), E(n0), ah(n0);
  for (size_t i = 0; i < n0; ++i) a0[i] = radians(py_mod(w.dir[i] - normal_az + 180.0, 360.0) - 180.0);
  breaking(w.H0.data(), w.T.data(), a0.data(), n0, Hb.data(), ab.data());
  const double lim = radians(89.0);
  for (size_t i = 0; i < n0; ++i) {
    E[i] = Hb[i] * Hb[i] / 16.0;
    const double Tm = std::max(w.T[i], 1.0);
    const double om = 2 * NPY_PI / Tm;
    double kk = om * om / 9.81;
    for (int it = 0; it < 60; ++it) kk = 0.5 * (kk + om * om / (9.81 * std::tanh(kk * depth)));
    const double ratio = (om / kk) / (9.81 * Tm / (2 * NPY_PI));
    const bool ok = (std::abs(a0[i]) < lim) && (w.H0[i] > 0.01);
    ah[i] = ok ? std::asin(std::clamp(std::sin(a0[i]) * ratio, -0.99, 0.99)) : 0.0;
  }
  const size_t n = (n0 / 3) * 3, m = n / 3;
  std::vector<double> th(m);
  for (size_t j = 0; j < m; ++j) {
    double b1[3], b2[3];
    for (int q = 0; q < 3; ++q) { b1[q] = E[3 * j + q] * ah[3 * j + q]; b2[q] = E[3 * j + q]; }
    th[j] = degrees(-np_sum(b1, 3) / std::max(np_sum(b2, 3), 1e-12)) + delta0;
  }
  return th;
}

double zero_drift_offset(const std::vector<double>& E, const std::vector<double>& phi) {
  const size_t n = E.size();
  std::vector<double> q(n), tmp(n);
  for (size_t i = 0; i < n; ++i) q[i] = std::pow(E[i], 1.25);
  double best = HUGE_VAL;
  int ib = 0;
  for (int k = 0; k < 4001; ++k) {
    // np.radians(np.linspace(-20, 20, 4001))
    const double deg = k == 4000 ? 20.0 : -20.0 + k * (40.0 / 4000.0);
    const double d = radians(deg);
    for (size_t i = 0; i < n; ++i) tmp[i] = q[i] * std::sin(2 * (phi[i] + d));
    const double v = std::abs(np_sum(tmp.data(), n));
    if (v < best) { best = v; ib = k; }
  }
  const double deg = ib == 4000 ? 20.0 : -20.0 + ib * (40.0 / 4000.0);
  return degrees(radians(deg));
}

}  // namespace coast

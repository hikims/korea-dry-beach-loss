// Reductions and statistics with numpy's conventions (pairwise summation, linear-interpolation percentiles).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace coast {

// numpy's pairwise summation of a contiguous float64 array (np.add.reduce)
inline double pairwise_sum(const double* a, size_t n) {
  if (n < 8) {
    double res = -0.0;
    for (size_t i = 0; i < n; ++i) res += a[i];
    return res;
  } else if (n <= 128) {
    double r[8];
    for (int j = 0; j < 8; ++j) r[j] = a[j];
    size_t i;
    for (i = 8; i < n - (n % 8); i += 8)
      for (int j = 0; j < 8; ++j) r[j] += a[i + j];
    double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) res += a[i];
    return res;
  } else {
    size_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
  }
}

inline double np_sum(const double* a, size_t n) { return pairwise_sum(a, n); }
inline double np_sum(const std::vector<double>& a) { return pairwise_sum(a.data(), a.size()); }
inline double np_mean(const std::vector<double>& a) { return np_sum(a) / double(a.size()); }
inline double np_mean(const double* a, size_t n) { return np_sum(a, n) / double(n); }

inline double np_var(const double* a, size_t n, int ddof = 0) {
  const double m = np_mean(a, n);
  std::vector<double> d(n);
  for (size_t i = 0; i < n; ++i) d[i] = (a[i] - m) * (a[i] - m);
  return np_sum(d) / double(n - ddof);
}
inline double np_std(const double* a, size_t n, int ddof = 0) { return std::sqrt(np_var(a, n, ddof)); }
inline double np_std(const std::vector<double>& a, int ddof = 0) { return np_std(a.data(), a.size(), ddof); }

template <class T> std::vector<double> to_double(const std::vector<T>& v) { return std::vector<double>(v.begin(), v.end()); }

// numpy.percentile / quantile with the default 'linear' method, on a copy
inline double quantile_sorted(const std::vector<double>& s, double q) {
  const size_t n = s.size();
  if (n == 0) return std::nan("");
  const double idx = q * double(n - 1);
  size_t lo = size_t(std::floor(idx));
  if (lo >= n - 1) return s[n - 1];
  const double t = idx - double(lo);
  const double a = s[lo], b = s[lo + 1];
  const double d = b - a;
  return t >= 0.5 ? b - d * (1.0 - t) : a + d * t;
}
inline double quantile(std::vector<double> v, double q) {
  for (auto x : v)
    if (std::isnan(x)) return std::nan("");
  std::sort(v.begin(), v.end());
  return quantile_sorted(v, q);
}
inline double percentile(std::vector<double> v, double p) { return quantile(std::move(v), p / 100.0); }
inline double median(std::vector<double> v) {
  const size_t n = v.size();
  if (n == 0) return std::nan("");
  for (auto x : v)
    if (std::isnan(x)) return std::nan("");
  std::sort(v.begin(), v.end());
  return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2.0;
}
inline std::vector<double> dropnan(const std::vector<double>& v) {
  std::vector<double> o;
  for (auto x : v)
    if (!std::isnan(x)) o.push_back(x);
  return o;
}
inline double nanmedian(const std::vector<double>& v) { return median(dropnan(v)); }
inline double nanmean(const std::vector<double>& v) {
  auto d = dropnan(v);
  return d.empty() ? std::nan("") : np_mean(d);
}
inline double nanstd(const std::vector<double>& v) {
  auto d = dropnan(v);
  return d.empty() ? std::nan("") : np_std(d);
}

inline double corrcoef(const std::vector<double>& x, const std::vector<double>& y) {
  const size_t n = x.size();
  const double mx = np_mean(x), my = np_mean(y);
  std::vector<double> xx(n), yy(n), xy(n);
  for (size_t i = 0; i < n; ++i) {
    xx[i] = (x[i] - mx) * (x[i] - mx);
    yy[i] = (y[i] - my) * (y[i] - my);
    xy[i] = (x[i] - mx) * (y[i] - my);
  }
  const double r = np_sum(xy) / std::sqrt(np_sum(xx) * np_sum(yy));
  return std::max(-1.0, std::min(1.0, r));
}

// straight-line least squares: returns {slope, intercept} (np.polyfit(x, y, 1))
inline std::pair<double, double> polyfit1(const std::vector<double>& x, const std::vector<double>& y) {
  const size_t n = x.size();
  const double mx = np_mean(x), my = np_mean(y);
  double sxx = 0.0, sxy = 0.0;
  for (size_t i = 0; i < n; ++i) {
    sxx += (x[i] - mx) * (x[i] - mx);
    sxy += (x[i] - mx) * (y[i] - my);
  }
  const double s = sxy / sxx;
  return {s, my - s * mx};
}

// least squares min |X b - y| by Householder QR. X: n rows, p columns, row-major.
inline std::vector<double> lstsq(std::vector<double> X, std::vector<double> y, size_t n, size_t p) {
  std::vector<double> diag(p);
  for (size_t k = 0; k < p; ++k) {
    double nrm = 0.0;
    for (size_t i = k; i < n; ++i) nrm += X[i * p + k] * X[i * p + k];
    nrm = std::sqrt(nrm);
    if (nrm == 0.0) { diag[k] = 0.0; continue; }
    if (X[k * p + k] > 0) nrm = -nrm;
    for (size_t i = k; i < n; ++i) X[i * p + k] /= -nrm;
    X[k * p + k] += 1.0;
    for (size_t j = k + 1; j < p; ++j) {
      double s = 0.0;
      for (size_t i = k; i < n; ++i) s += X[i * p + k] * X[i * p + j];
      s = -s / X[k * p + k];
      for (size_t i = k; i < n; ++i) X[i * p + j] += s * X[i * p + k];
    }
    double s = 0.0;
    for (size_t i = k; i < n; ++i) s += X[i * p + k] * y[i];
    s = -s / X[k * p + k];
    for (size_t i = k; i < n; ++i) y[i] += s * X[i * p + k];
    diag[k] = nrm;
  }
  std::vector<double> b(p, 0.0);
  for (size_t k = p; k-- > 0;) {
    if (diag[k] == 0.0) { b[k] = 0.0; continue; }
    double s = y[k];
    for (size_t j = k + 1; j < p; ++j) s -= X[k * p + j] * b[j];
    b[k] = s / diag[k];
  }
  return b;
}

// cumulative trapezoid starting at 0 (np.concatenate([[0], np.cumsum(0.5 (f[1:]+f[:-1]) diff(t))]))
inline std::vector<double> cumtrapz0(const std::vector<double>& f, const std::vector<double>& t) {
  std::vector<double> o(f.size(), 0.0);
  double c = 0.0;
  for (size_t i = 1; i < f.size(); ++i) {
    c += 0.5 * (f[i] + f[i - 1]) * (t[i] - t[i - 1]);
    o[i] = c;
  }
  return o;
}

// np.interp (x ascending), bit-identical to numpy on arm64
inline double interp(double x, const std::vector<double>& xp, const std::vector<double>& fp) {
  const size_t n = xp.size();
  if (x <= xp[0]) return fp[0];
  if (x >= xp[n - 1]) return fp[n - 1];
  size_t j = std::upper_bound(xp.begin(), xp.end(), x) - xp.begin() - 1;
  if (xp[j] == x) return fp[j];
  const double s = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
  return std::fma(s, x - xp[j], fp[j]);  // numpy's interp is compiled with fused multiply-add on arm64
}

inline std::vector<double> linspace(double a, double b, size_t n) {
  std::vector<double> v(n);
  if (n == 1) { v[0] = a; return v; }
  const double step = (b - a) / double(n - 1);
  for (size_t i = 0; i < n; ++i) v[i] = double(i) * step + a;
  v[n - 1] = b;
  return v;
}
inline std::vector<double> logspace(double a, double b, size_t n) {
  auto v = linspace(a, b, n);
  for (auto& x : v) x = std::pow(10.0, x);
  return v;
}

// standard normal cdf and quantile (Wichura AS241, relative accuracy about 1e-16)
inline double norm_cdf(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }
double norm_ppf(double p);

}  // namespace coast

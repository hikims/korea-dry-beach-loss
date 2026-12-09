// numpy conventions needed by the drivers of code/ that are not in the shared core:
// float32 reductions (numpy reduces float32 arrays with float32 pairwise sums), axis-0 means (sequential),
// unicode string arrays for .npz files, and a few array helpers.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "coast/ndarray.hpp"
#include "coast/npy.hpp"
#include "coast/stats.hpp"

namespace coast::code {

// numpy's pairwise summation with float32 accumulators (np.add.reduce of a contiguous float32 array)
inline float pairwise_sum32(const float* a, size_t n) {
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
  } else {
    size_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum32(a, n2) + pairwise_sum32(a + n2, n - n2);
  }
}
// arr.mean() of a contiguous float32 array (float32 result)
inline float mean32(const float* a, size_t n) { return pairwise_sum32(a, n) / float(n); }
inline float mean32(const std::vector<float>& a) { return mean32(a.data(), a.size()); }
// arr.std() of a contiguous float32 array
inline float std32(const float* a, size_t n) {
  const float m = mean32(a, n);
  std::vector<float> d(n);
  for (size_t i = 0; i < n; ++i) {
    const float x = a[i] - m;
    d[i] = x * x;
  }
  return std::sqrt(pairwise_sum32(d.data(), n) / float(n));
}
inline float std32(const std::vector<float>& a) { return std32(a.data(), a.size()); }
// np.median of float32 values (float32 result)
inline float median32(std::vector<float> v) {
  const size_t n = v.size();
  std::sort(v.begin(), v.end());
  if (n % 2) return v[n / 2];
  float s = -0.0f;
  s += v[n / 2 - 1];
  s += v[n / 2];
  return s / 2.0f;
}

// a.mean(axis=0) of a C-ordered (M, N) float64 array: numpy adds the rows one after the other
inline std::vector<double> mean_axis0(const Nd<double>& a) {
  const size_t M = a.dim(0), N = a.dim(1);
  std::vector<double> s(a.row(0), a.row(0) + N);
  for (size_t m = 1; m < M; ++m)
    for (size_t j = 0; j < N; ++j) s[j] += a(m, j);
  for (auto& x : s) x /= double(M);
  return s;
}

// numpy unicode array (<U width) from strings
inline void npz_add_strings(Npz& z, const std::string& name, const std::vector<std::string>& s) {
  size_t w = 1;
  for (auto& x : s) w = std::max(w, x.size());
  std::vector<uint32_t> buf(w * s.size(), 0);
  for (size_t i = 0; i < s.size(); ++i)
    for (size_t k = 0; k < s[i].size(); ++k) buf[i * w + k] = (unsigned char)s[i][k];
  z.add_raw(name, "<U" + std::to_string(w), 4 * w, {s.size()}, reinterpret_cast<const char*>(buf.data()),
            buf.size() * 4);
}

// np.interp as numpy computes it on this platform: numpy's C loop is compiled with floating-point contraction,
// so slope * (x - xp[j]) + fp[j] is one fused multiply-add (coast::interp in stats.hpp rounds twice).
inline double np_interp(double x, const std::vector<double>& xp, const std::vector<double>& fp) {
  const size_t n = xp.size();
  if (std::isnan(x)) return x;
  if (x < xp[0]) return fp[0];
  if (x >= xp[n - 1]) return fp[n - 1];
  const size_t j = size_t(std::upper_bound(xp.begin(), xp.end(), x) - xp.begin()) - 1;
  if (xp[j] == x) return fp[j];
  const double slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
  double r = std::fma(slope, x - xp[j], fp[j]);
  if (std::isnan(r)) {
    r = std::fma(slope, x - xp[j + 1], fp[j + 1]);
    if (std::isnan(r) && fp[j] == fp[j + 1]) r = fp[j];
  }
  return r;
}

inline double ptp(const double* a, size_t n) {
  auto mm = std::minmax_element(a, a + n);
  return *mm.second - *mm.first;
}

// round(x, 1) of Python for the timing fields
inline double round1(double x) { return std::round(x * 10.0) / 10.0; }

}  // namespace coast::code

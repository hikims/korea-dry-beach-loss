// Small dense linear algebra (row-major), enough for the moment closures of the analytic theory.
#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace coast {

struct Mat {
  size_t r = 0, c = 0;
  std::vector<double> v;
  Mat() = default;
  Mat(size_t r_, size_t c_, double f = 0.0) : r(r_), c(c_), v(r_ * c_, f) {}
  static Mat eye(size_t n, double s = 1.0) {
    Mat m(n, n);
    for (size_t i = 0; i < n; ++i) m(i, i) = s;
    return m;
  }
  double& operator()(size_t i, size_t j) { return v[i * c + j]; }
  double operator()(size_t i, size_t j) const { return v[i * c + j]; }
  Mat T() const {
    Mat o(c, r);
    for (size_t i = 0; i < r; ++i)
      for (size_t j = 0; j < c; ++j) o(j, i) = (*this)(i, j);
    return o;
  }
  Mat operator+(const Mat& b) const { Mat o = *this; for (size_t i = 0; i < v.size(); ++i) o.v[i] += b.v[i]; return o; }
  Mat operator-(const Mat& b) const { Mat o = *this; for (size_t i = 0; i < v.size(); ++i) o.v[i] -= b.v[i]; return o; }
  Mat operator*(double s) const { Mat o = *this; for (auto& x : o.v) x *= s; return o; }
  Mat& operator+=(const Mat& b) { for (size_t i = 0; i < v.size(); ++i) v[i] += b.v[i]; return *this; }
  Mat& operator-=(const Mat& b) { for (size_t i = 0; i < v.size(); ++i) v[i] -= b.v[i]; return *this; }
};

inline Mat matmul(const Mat& a, const Mat& b) {
  if (a.c != b.r) throw std::runtime_error("matmul: shape");
  Mat o(a.r, b.c);
  for (size_t i = 0; i < a.r; ++i)
    for (size_t k = 0; k < a.c; ++k) {
      const double x = a(i, k);
      if (x == 0.0) continue;
      const double* br = &b.v[k * b.c];
      double* orow = &o.v[i * o.c];
      for (size_t j = 0; j < b.c; ++j) orow[j] += x * br[j];
    }
  return o;
}
inline std::vector<double> matvec(const Mat& a, const std::vector<double>& x) {
  std::vector<double> o(a.r, 0.0);
  for (size_t i = 0; i < a.r; ++i)
    for (size_t j = 0; j < a.c; ++j) o[i] += a(i, j) * x[j];
  return o;
}
inline Mat outer(const std::vector<double>& a, const std::vector<double>& b) {
  Mat o(a.size(), b.size());
  for (size_t i = 0; i < a.size(); ++i)
    for (size_t j = 0; j < b.size(); ++j) o(i, j) = a[i] * b[j];
  return o;
}

// lower Cholesky factor; returns false if the matrix is not positive definite
inline bool cholesky(const Mat& A, Mat& L) {
  const size_t n = A.r;
  L = Mat(n, n);
  for (size_t j = 0; j < n; ++j) {
    double s = A(j, j);
    for (size_t k = 0; k < j; ++k) s -= L(j, k) * L(j, k);
    if (!(s > 0.0)) return false;
    L(j, j) = std::sqrt(s);
    for (size_t i = j + 1; i < n; ++i) {
      double t = A(i, j);
      for (size_t k = 0; k < j; ++k) t -= L(i, k) * L(j, k);
      L(i, j) = t / L(j, j);
    }
  }
  return true;
}

// symmetric eigen-decomposition by cyclic Jacobi: A = V diag(w) V^T, eigenvalues ascending
inline void eigh(const Mat& A0, std::vector<double>& w, Mat& V) {
  const size_t n = A0.r;
  Mat A = A0;
  V = Mat::eye(n);
  for (int sweep = 0; sweep < 100; ++sweep) {
    double off = 0.0;
    for (size_t i = 0; i < n; ++i)
      for (size_t j = i + 1; j < n; ++j) off += A(i, j) * A(i, j);
    if (off < 1e-30) break;
    for (size_t p = 0; p < n; ++p)
      for (size_t q = p + 1; q < n; ++q) {
        if (std::abs(A(p, q)) < 1e-300) continue;
        const double theta = (A(q, q) - A(p, p)) / (2 * A(p, q));
        const double t = (theta >= 0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1));
        const double c = 1 / std::sqrt(t * t + 1), s = t * c;
        for (size_t k = 0; k < n; ++k) {
          const double akp = A(k, p), akq = A(k, q);
          A(k, p) = c * akp - s * akq;
          A(k, q) = s * akp + c * akq;
        }
        for (size_t k = 0; k < n; ++k) {
          const double apk = A(p, k), aqk = A(q, k);
          A(p, k) = c * apk - s * aqk;
          A(q, k) = s * apk + c * aqk;
        }
        for (size_t k = 0; k < n; ++k) {
          const double vkp = V(k, p), vkq = V(k, q);
          V(k, p) = c * vkp - s * vkq;
          V(k, q) = s * vkp + c * vkq;
        }
      }
  }
  w.resize(n);
  std::vector<size_t> idx(n);
  for (size_t i = 0; i < n; ++i) { w[i] = A(i, i); idx[i] = i; }
  std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return w[a] < w[b]; });
  std::vector<double> ws(n);
  Mat Vs(n, n);
  for (size_t j = 0; j < n; ++j) {
    ws[j] = w[idx[j]];
    for (size_t i = 0; i < n; ++i) Vs(i, j) = V(i, idx[j]);
  }
  w = ws;
  V = Vs;
}

// inverse by Gauss-Jordan with partial pivoting
inline Mat inv(const Mat& A) {
  const size_t n = A.r;
  Mat a = A, b = Mat::eye(n);
  for (size_t col = 0; col < n; ++col) {
    size_t piv = col;
    for (size_t i = col + 1; i < n; ++i)
      if (std::abs(a(i, col)) > std::abs(a(piv, col))) piv = i;
    if (a(piv, col) == 0.0) throw std::runtime_error("inv: singular matrix");
    if (piv != col)
      for (size_t j = 0; j < n; ++j) { std::swap(a(col, j), a(piv, j)); std::swap(b(col, j), b(piv, j)); }
    const double d = a(col, col);
    for (size_t j = 0; j < n; ++j) { a(col, j) /= d; b(col, j) /= d; }
    for (size_t i = 0; i < n; ++i) {
      if (i == col) continue;
      const double f = a(i, col);
      if (f == 0.0) continue;
      for (size_t j = 0; j < n; ++j) { a(i, j) -= f * a(col, j); b(i, j) -= f * b(col, j); }
    }
  }
  return b;
}

// square root factor F with F F^T = C: Cholesky, or the eigen-decomposition when C is only semi-definite
inline Mat sqrt_factor(const Mat& C) {
  Mat L;
  if (cholesky(C, L)) return L;
  std::vector<double> w;
  Mat V;
  eigh(C, w, V);
  for (size_t j = 0; j < w.size(); ++j) {
    const double s = std::sqrt(std::max(w[j], 1e-9));
    for (size_t i = 0; i < V.r; ++i) V(i, j) *= s;
  }
  return V;
}

}  // namespace coast

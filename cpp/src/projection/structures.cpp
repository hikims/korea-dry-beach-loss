#include "coast/projection/structures.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <set>

namespace coast::proj {

double pyround(double x, int nd) {
  // correctly rounded decimal rounding (repr-based, as CPython's round for floats)
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.*f", nd, x);  // glibc/libc printf rounds the exact binary value half-even
  return std::strtod(buf, nullptr);
}

Json layout_json(const Layout& l) {
  Json a = Json::array();
  for (auto& s : l) {
    Json r = Json::array();
    r.push(Json(s.type));
    r.push(Json(s.y1));
    r.push(Json(s.y2));
    r.push(Json(s.X));
    r.push(Json(s.Kt));
    a.push(r);
  }
  return a;
}

Layout existing(double L) { return {{0, -450.0, 1.0, 660.0, 0.0}, {0, L + 340.0, -1.0, 300.0, 0.0}}; }

Layout detached(double B, double G, double X, double Kt, double z0, double z1) {
  Layout out;
  double y = z0;
  while (y + B <= z1 + 1e-6) {
    out.push_back({2, y, y + B, X, Kt});
    y += B + G;
  }
  return out;
}

Layout groynes(double Lg, double spacing, double z0, double z1) {
  // np.arange(z0 + 50, z1 + 1e-6, spacing)
  const double start = z0 + 50.0, stop = z1 + 1e-6;
  const long n = long(std::ceil((stop - start) / spacing));
  Layout out;
  for (long k = 0; k < n; ++k) out.push_back({1, start + double(k) * spacing, 0.0, Lg, 0.0});
  return out;
}

Layout operator+(Layout a, const Layout& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

Table make_table(const Layout& st, const Nd<double>& Ey, const Nd<double>& Py,
                 const std::function<const Nd<double>&(double)>& tip, int N, double dy, int rule) {
  Table t;
  for (auto& s : st)
    if (s.type == 1) {
      t.gf.push_back(int64_t(std::nearbyint(s.y1 / dy)));
      t.gl.push_back(s.X);
    }
  const size_t nwy = Ey.dim(0), ns = Ey.dim(1);
  if (st.empty()) {
    t.K = Nd<float>({nwy, ns, size_t(N)}, 1.0f);
    return t;
  }
  std::set<double> ds;
  for (auto& s : st) ds.insert(pyround(s.X * TAN_BETA, 3));
  std::vector<double> depths(ds.begin(), ds.end());
  Nd<double> TH({depths.size(), nwy, ns});
  for (size_t d = 0; d < depths.size(); ++d) {
    const auto& th = tip(depths[d]);
    std::copy(th.v.begin(), th.v.end(), TH.v.begin() + d * nwy * ns);
  }
  std::vector<Structure> arr;
  for (auto& s : st) {
    const double d = pyround(s.X * TAN_BETA, 3);
    const int di = int(std::find(depths.begin(), depths.end(), d) - depths.begin());
    arr.push_back({s.type, s.y1, s.y2, s.X, s.Kt, di});
  }
  t.K = ktable(Ey, Py, TH, arr, N, dy, TAN_BETA, rule);
  return t;
}

Nd<int64_t> cols(const Nd<int64_t>& o, size_t c0, size_t c1) {
  const size_t M = o.dim(0), n = o.dim(1);
  Nd<int64_t> r({M, c1 - c0});
  for (size_t m = 0; m < M; ++m)
    for (size_t c = c0; c < c1; ++c) r(m, c - c0) = o.v[m * n + c];
  return r;
}

}  // namespace coast::proj

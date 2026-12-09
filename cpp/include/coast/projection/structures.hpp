// Layouts of structures and sheltering tables (port of the helpers of projection/struct_mangsang.py and
// projection/salient_model.py).
#pragma once
#include <functional>
#include <string>
#include <vector>

#include "coast/json.hpp"
#include "coast/model.hpp"
#include "coast/ndarray.hpp"

namespace coast::proj {

constexpr double TAN_BETA = 1.0 / 50.0;
inline double eps2_of(double k2k1) { return std::sqrt(2.0) * k2k1 / TAN_BETA; }
double pyround(double x, int nd);  // Python's round(x, nd) for the values used here

struct St {  // (type, y1, y2, X, Kt) as in struct_mangsang.py
  int type;
  double y1, y2, X, Kt;
};
using Layout = std::vector<St>;
Json layout_json(const Layout& l);

Layout existing(double L);
Layout detached(double B, double G, double X, double Kt, double z0 = 150.0, double z1 = 2000.0);
Layout groynes(double Lg, double spacing, double z0 = 150.0, double z1 = 2000.0);
Layout operator+(Layout a, const Layout& b);

struct Table {
  Nd<float> K;  // (nwy, steps, N)
  std::vector<int64_t> gf;
  std::vector<double> gl;
};
// sheltering table of a layout; tip(depth) gives the (nwy, steps) wave angle at a depth [deg]
Table make_table(const Layout& st, const Nd<double>& Ey, const Nd<double>& Py,
                 const std::function<const Nd<double>&(double)>& tip, int N, double dy, int rule = 0);

// columns [c0, c1) of an (M, n) order array
Nd<int64_t> cols(const Nd<int64_t>& o, size_t c0, size_t c1);

}  // namespace coast::proj

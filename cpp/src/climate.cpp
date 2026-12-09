#include "coast/climate.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "coast/json.hpp"
#include "coast/stats.hpp"

namespace coast {

int Climate::station_id(const std::string& s) {
  static const std::map<std::string, int> m = {{"sokcho", 1365}, {"mukho", 1108}, {"pohang", 1324}, {"ulsan", 997}, {"busan", 955}};
  return m.at(s);
}
double Climate::station_lat(const std::string& s) {
  static const std::map<std::string, double> m = {{"sokcho", 38.207}, {"mukho", 37.550}, {"pohang", 36.047}, {"ulsan", 35.502}, {"busan", 35.096}};
  return m.at(s);
}
const std::vector<std::string>& Climate::ssp() {
  static const std::vector<std::string> v = {"ssp119", "ssp126", "ssp245", "ssp370", "ssp585"};
  return v;
}
const std::vector<std::pair<double, std::string>>& Climate::warming() {
  static const std::vector<std::pair<double, std::string>> v = {{1.5, "tlim1.5win0.25"}, {2.0, "tlim2.0win0.25"},
                                                                 {3.0, "tlim3.0win0.25"}, {4.0, "tlim4.0win0.25"},
                                                                 {5.0, "tlim5.0win0.25"}};
  return v;
}

const Climate::Table& Climate::table(const std::string& station, const std::string& scenario, const std::string& process) {
  const std::string key = station + "|" + scenario + "|" + process;
  auto it = cache_.find(key);
  if (it != cache_.end()) return it->second;
  Json j = Json::load(dir_ + "/psmsl_" + std::to_string(station_id(station)) + ".json");
  for (auto& r : j.elems()) {
    if (r.at("process").str() == process && r.at("confidence").str() == "medium" && r.at("scenario").str() == scenario) {
      Table t;
      t.year = r.at("year").nums();
      for (const char* q : {"height_5", "height_17", "height_50", "height_83", "height_95"}) t.h.push_back(r.at(q).nums());
      return cache_[key] = t;
    }
  }
  throw std::runtime_error("AR6 table not found: " + key);
}

Nd<double> Climate::rise(const std::string& station, const std::string& scenario, const std::vector<double>& years,
                         const std::vector<double>& u, double base) {
  const Table& t = table(station, scenario);
  static const std::vector<double> ZQ = {norm_ppf(0.05), norm_ppf(0.17), norm_ppf(0.50), norm_ppf(0.83), norm_ppf(0.95)};
  const size_t ny = t.year.size();
  Nd<double> out({u.size(), years.size()});
  for (size_t r = 0; r < u.size(); ++r) {
    const double z = norm_ppf(std::clamp(u[r], 0.01, 0.99));
    std::vector<double> hz(ny);
    for (size_t k = 0; k < ny; ++k) {
      std::vector<double> col = {t.h[0][k], t.h[1][k], t.h[2][k], t.h[3][k], t.h[4][k]};
      if (z < ZQ[0]) hz[k] = col[0] + (z - ZQ[0]) * (col[1] - col[0]) / (ZQ[1] - ZQ[0]);
      else if (z > ZQ[4]) hz[k] = col[4] + (z - ZQ[4]) * (col[4] - col[3]) / (ZQ[4] - ZQ[3]);
      else hz[k] = interp(z, ZQ, col);
    }
    Pchip f(t.year, hz);
    const double f0 = f(base);
    for (size_t k = 0; k < years.size(); ++k) out(r, k) = f(years[k]) - f0;
  }
  return out;
}

namespace {
int sgn(double x) { return (x > 0) - (x < 0); }
double edge(double h0, double h1, double m0, double m1) {
  double d = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
  if (sgn(d) != sgn(m0)) d = 0.0;
  else if (sgn(m0) != sgn(m1) && std::abs(d) > 3.0 * std::abs(m0)) d = 3.0 * m0;
  return d;
}
}  // namespace

Pchip::Pchip(std::vector<double> x, std::vector<double> y) : x_(std::move(x)) {
  const size_t n = x_.size();
  std::vector<double> h(n - 1), m(n - 1), d(n);
  for (size_t k = 0; k + 1 < n; ++k) {
    h[k] = x_[k + 1] - x_[k];
    m[k] = (y[k + 1] - y[k]) / h[k];
  }
  if (n == 2) {
    d[0] = d[1] = m[0];
  } else {
    for (size_t k = 1; k + 1 < n; ++k) {
      const double w1 = 2 * h[k] + h[k - 1], w2 = h[k] + 2 * h[k - 1];
      const bool cond = sgn(m[k]) != sgn(m[k - 1]) || m[k] == 0.0 || m[k - 1] == 0.0;
      d[k] = cond ? 0.0 : 1.0 / ((w1 / m[k - 1] + w2 / m[k]) / (w1 + w2));
    }
    d[0] = edge(h[0], h[1], m[0], m[1]);
    d[n - 1] = edge(h[n - 2], h[n - 3], m[n - 2], m[n - 3]);
  }
  c0_.resize(n - 1); c1_.resize(n - 1); c2_.resize(n - 1); c3_.resize(n - 1);
  for (size_t k = 0; k + 1 < n; ++k) {
    const double t = (d[k] + d[k + 1] - 2 * m[k]) / h[k];
    c0_[k] = t / h[k];
    c1_[k] = (m[k] - d[k]) / h[k] - t;
    c2_[k] = d[k];
    c3_[k] = y[k];
  }
}

double Pchip::operator()(double t) const {
  const size_t n = x_.size();
  size_t k;
  if (t < x_[0]) k = 0;
  else {
    k = std::upper_bound(x_.begin(), x_.end(), t) - x_.begin() - 1;
    if (k > n - 2) k = n - 2;
  }
  const double dx = t - x_[k];
  return ((c0_[k] * dx + c1_[k]) * dx + c2_[k]) * dx + c3_[k];
}

}  // namespace coast

// Relative sea level at East Coast tide gauges from the IPCC AR6 projections (medium confidence), as served by the
// NASA sea level projection tool (projection/data/ar6/psmsl_<id>.json). Port of projection/climate.py.
// Scenarios: ssp119 ... ssp585 and warming levels tlim1.5win0.25 ... tlim5.0win0.25. Heights relative to 1995-2014;
// quantiles 5, 17, 50, 83, 95 % every ten years.
#pragma once
#include <map>
#include <string>
#include <vector>

#include "coast/ndarray.hpp"

namespace coast {

class Climate {
 public:
  explicit Climate(std::string ar6_dir) : dir_(std::move(ar6_dir)) {}
  static int station_id(const std::string& station);
  static double station_lat(const std::string& station);
  static const std::vector<std::string>& ssp();
  static const std::vector<std::pair<double, std::string>>& warming();

  struct Table {
    std::vector<double> year;
    std::vector<std::vector<double>> h;  // [5 quantiles][years]
  };
  const Table& table(const std::string& station, const std::string& scenario, const std::string& process = "total");

  // Sea-level rise [m] since `base` along the quantile paths u (one row per value of u) at the given years.
  // Between the tabulated quantiles the height is interpolated linearly in the normal score and extrapolated with
  // the end slopes (u clipped to 1-99 %); in time a PCHIP interpolant is used.
  Nd<double> rise(const std::string& station, const std::string& scenario, const std::vector<double>& years,
                  const std::vector<double>& u, double base = 2021.0);
  double rise1(const std::string& station, const std::string& scenario, double year, double u = 0.5, double base = 2021.0) {
    return rise(station, scenario, {year}, {u}, base)(0, 0);
  }

 private:
  std::string dir_;
  std::map<std::string, Table> cache_;
};

// monotone piecewise cubic Hermite interpolation of scipy.interpolate.PchipInterpolator (extrapolating)
class Pchip {
 public:
  Pchip(std::vector<double> x, std::vector<double> y);
  double operator()(double t) const;

 private:
  std::vector<double> x_, c0_, c1_, c2_, c3_;
};

}  // namespace coast

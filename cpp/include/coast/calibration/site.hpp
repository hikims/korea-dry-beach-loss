// Calibration of the shoreline PDE against satellite-derived shorelines (C++ port of calibration/sitecfg.py and
// calibration/hindcast.py).
//
// Observed waterline position on transect i at time t
//     d_i(t) = o_i + S(s_i, t) + v (t - t0) + g * w(t) [+ h * cot(sun elevation)] + noise
// S = PDE solution driven by the reanalysis waves, o_i, v, g, h by linear least squares (see hindcast.py).
// The arithmetic follows numpy's order of operations (sequential column sums, pairwise sums of whole arrays) so that
// the model fields and the cost agree with the Python code to rounding (lstsq / polyfit use other factorizations
// than LAPACK and differ in the last digits).
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "coast/json.hpp"
#include "coast/ndarray.hpp"
#include "coast/rng.hpp"

namespace coast::cal {

// ---------------------------------------------------------------- site configuration (sitecfg.py)
struct Period {
  bool defined = false;
  int64_t t0 = 0, t1 = 0;  // hours since epoch
};

struct SiteCfg {
  std::string key, name, sensor;
  double lat = 0, lon = 0;
  std::string out, fig, sds, waves, pos_key;
  std::string origin_name;
  std::array<std::string, 2> end_names;
  std::vector<std::string> regressors;
  std::vector<std::pair<std::string, std::vector<std::string>>> baselines;  // ordered
  Period periods[3];
  std::string period_names[3];  // empty where None
  double boot_block_years = 1.0;
  // twin experiment
  double twin_common = 4.5, twin_rotation = 8.5, twin_transect = 6.5, twin_setup = -1.4;
  std::vector<double> twin_weak{-0.02, -0.24, -0.6, 430.0};
  // used to resolve relative paths
  std::string root;  // <project>/calibration
  std::string path(const std::string& rel) const { return root + "/" + rel; }
};

// site from argv ("--site NAME" or a bare name) or $COAST_SITE (default gungchon); removes the consumed args
SiteCfg site_config(const std::string& key);
SiteCfg site_from_args(int& argc, char** argv);

// ---------------------------------------------------------------- hindcast constants
constexpr double DTF = 3.0, DC = 8.0;
constexpr int EVERY = 2, SPIN_Y = 3, EDGE = 1;
constexpr double B_EQ = 0.05;
extern const char* const NAMES[5];
extern const double LO[5], HI[5];

using Mat2 = Nd<double>;  // (rows, cols) row-major

struct Linear {
  std::vector<double> off;                                // transect offsets
  std::vector<std::pair<std::string, double>> beta;       // regressor coefficients (ordered)
};

struct Shelter {
  double ell, k21;
};

class Site {
 public:
  Site(const SiteCfg& cfg, const std::string& pos_key = "");

  const SiteCfg& cfg;
  Json T;                       // transects.json
  std::vector<double> s;        // alongshore coordinate of the transects
  int N = 0;
  double dy = 0, L = 0;
  // forcing (3-hourly)
  std::vector<int64_t> ftime;
  std::vector<double> fE, fphi, fH0, fT;
  // observations after QC
  std::vector<int64_t> t;       // hours since epoch
  Mat2 obs;                     // (nt, N), NaN where missing
  std::vector<std::string> platform;
  std::vector<double> ty;       // years since 2000
  std::vector<int64_t> idx;     // model output index of each observation
  std::vector<double> w;        // set-up scale sqrt(H0 L0)
  int nspin = 0;
  std::vector<double> E, phi0;  // forcing with spin-up
  std::vector<uint8_t> m_cal, m_val, m_post;
  std::map<std::string, std::vector<double>> reg;
  double delta0 = 0;
  std::vector<std::string> use;  // regressors of the linear part

  size_t nt() const { return t.size(); }
  std::vector<double> sun_elevation() const;
  std::vector<double> theta(const std::vector<double>& x) const;
  // model shoreline at the observation times (nt, N); full = every model output after the spin-up
  Mat2 run(const std::vector<double>& th, const std::optional<Shelter>& shelter = std::nullopt, bool full = false) const;
  Linear linear(const Mat2& S, const std::vector<uint8_t>& mask, const std::vector<double>* weights = nullptr) const;
  Linear linear_use(const Mat2& S, const std::vector<uint8_t>& mask, const std::vector<std::string>& use_,
                    const std::vector<double>* weights = nullptr) const;
  Mat2 predict(const Mat2& S, const Linear& lin) const;
  double cost(const std::vector<double>& x, const std::optional<Shelter>& shelter = std::nullopt,
              const std::vector<uint8_t>* mask = nullptr, double huber = 15.0,
              const std::vector<double>* weights = nullptr) const;
  double rmse(const Mat2& pred, const std::vector<uint8_t>& mask) const;
  // alongshore mean and rotation of each row of X - off where the observations are valid
  std::pair<std::vector<double>, std::vector<double>> modes(const Mat2& X, const std::vector<double>* off = nullptr) const;
  Mat2 zero() const { return Mat2({nt(), (size_t)N}, 0.0); }
  std::vector<double> lin_series(const Linear& lin) const;  // sum_k beta_k reg_k
};

// ---------------------------------------------------------------- helpers
// numpy Generator.standard_normal (ziggurat) on a PCG64 stream
double np_standard_normal(Pcg64& rng);
// Python round(x, nd)
double py_round(double x, int nd);
// hours since epoch -> year, month (0-11), start of year/day in hours
int year_of(int64_t h);
int month0_of(int64_t h);
int64_t year_start(int64_t h);
int64_t day_start(int64_t h);
// np.polyfit(x, y, 1) -> {slope, intercept} via least squares on the scaled Vandermonde matrix
std::pair<double, double> polyfit_line(const std::vector<double>& x, const std::vector<double>& y);
// np.corrcoef(x, y)[0, 1]
double np_corr(const std::vector<double>& x, const std::vector<double>& y);
// numpy-style nanmean of a flat selection (nansum pairwise / count)
double nanmean_flat(const std::vector<double>& v);
std::vector<double> select(const std::vector<double>& v, const std::vector<uint8_t>& m);
std::vector<uint8_t> mask_and(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b);
size_t count(const std::vector<uint8_t>& m);
// write an npz entry of datetime64[h]
void npz_add_hours(Npz& z, const std::string& name, const std::vector<int64_t>& h);
// seconds since a steady clock reference
double wall_seconds();

}  // namespace coast::cal

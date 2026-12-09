// Shared pieces of the projection drivers (port of projection/*.py):
//   - numpy reduction semantics for float32 arrays (the ensemble statistics of the Python code were float32)
//   - the Mangsang-Okgye site of calibration/hindcast.Site (forcing, zero-drift offset, wave years, member order)
//   - first-loss framework of projection/vuln.py (first_loss, summary)
//   - nourishment and diffusivity of projection/measures.py
#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "coast/climate.hpp"
#include "coast/json.hpp"
#include "coast/model.hpp"
#include "coast/ndarray.hpp"
#include "coast/rng.hpp"
#include "coast/stats.hpp"
#include "coast/waves.hpp"

namespace coast::proj {

constexpr double NPI = 3.141592653589793238462643383279502884;
inline double radians(double x) { return x * (NPI / 180.0); }
inline double degrees(double x) { return x * (180.0 / NPI); }

std::string root();      // project folder
std::string pdir();      // <root>/projection
std::string outdir();    // <root>/projection/out

constexpr int Y0 = 2026, Y1 = 2100, NYEARS = Y1 - Y0 + 1, SPIN = 300, STEPS = 2920;
constexpr double DC = 8.0, B_EQ = 0.05, DTF = 3.0;

// ------------------------------------------------------------------ numpy semantics (float32 and float64)
float pw_f32(const float* a, size_t n);                              // np.add.reduce of a contiguous float32 run
inline float mean_f32(const float* a, size_t n) { return pw_f32(a, n) / float(n); }
float std_f32(const float* a, size_t n);                             // a.std() of a contiguous float32 array
std::vector<float> mean_lead_f32(const float* a, size_t R, size_t N);   // a.mean(axis=leading) for (R, N)
std::vector<float> std_lead_f32(const float* a, size_t R, size_t N);
std::vector<float> mean_last_f32(const float* a, size_t R, size_t N);   // a.mean(axis=-1) -> (R,)
float median_f32(std::vector<float> v);                              // np.median of float32
float quantile_f32(std::vector<float> v, double q);                  // np.quantile (linear) of float32
double np_nanmean(const std::vector<double>& v);                        // np.nanmean (NaN -> 0, pairwise, / count)
double nanmax(const std::vector<double>& v);
size_t nanargmax(const std::vector<double>& v);
double np_median(std::vector<double> v);
std::vector<double> np_linspace(double a, double b, size_t n);
double np_interp(double x, const std::vector<double>& xp, const std::vector<double>& fp);  // np.interp, bitwise

// pack of struct_mangsang: clip(round(x * 100), -32000, 32000).astype(int16) for float32 x
inline int16_t pack(float x) {
  float y = std::nearbyint(x * 100.0f);
  y = std::min(32000.0f, std::max(-32000.0f, y));
  return int16_t(y);
}

// json.dump with ensure_ascii=True: non-ASCII characters as \uXXXX (surrogate pairs above U+FFFF)
std::string ascii_escape(const std::string& utf8);
// Python's repr of a float (the core coast::repr writes 5e-04 for 0.0005: it picks the shorter of the two notations)
std::string py_repr(double x);
std::string fix_numbers(const std::string& json_text);  // numbers in exponent notation rewritten with py_repr
void save_json(const Json& j, const std::string& path, bool ensure_ascii);

// ------------------------------------------------------------------ waves cut into July-June wave years
struct WaveYears {
  int i0 = 0, nwy = 0;
  Nd<double> Ey, Py;  // (nwy, STEPS)
};
// f: 3-hourly forcing; delta_rad added to the breaker angle
WaveYears cut_years(const ModelForcing& f, double delta_rad);
// rng.integers(0, nwy, size=(M, ny)) on an existing generator
Nd<int64_t> draw_order(Pcg64& rng, size_t M, size_t ny, int64_t nwy);
// argmin over d in np.radians(np.linspace(-lim, lim, n))[::stride] of |sum E^1.25 sin 2(phi + d)|; returns d [rad]
double zero_drift(const std::vector<double>& E, const std::vector<double>& phi, double lim, int n, int stride);

struct ParamSet {
  std::string name;
  double a, ce, ca, kappa;
};

// Mangsang-Okgye as calibration/hindcast.Site with COAST_SITE=mangsang
struct Mangsang {
  int N = 0;
  double dy = 0, L = 0, az = 0, delta0 = 0;  // delta0 in degrees
  Json theta;
  WaveRecord rec;
  ModelForcing f;
  WaveYears wy;
  std::vector<ParamSet> sets;  // calibrated, rotation, idealised
  Mangsang();
  Nd<int64_t> order(size_t M) const;  // default_rng(20261207).integers(0, nwy, (M, SPIN + NYEARS))
  const Nd<double>& tip_angle(double depth);  // (nwy, STEPS) wave angle [deg] at a depth
 private:
  std::map<double, Nd<double>> th_;
  std::mutex mu_;
};

// ------------------------------------------------------------------ first-loss framework (vuln.py)
struct LossOpt {
  std::string scenario = "ssp245";
  double F = 60.0, Wc = 5.0;
  std::string station = "mukho";
  uint64_t seed = 1;
  std::optional<double> u;               // fixed sea-level quantile
  const std::vector<double>* w0 = nullptr;
  bool waves = true;
  const Nd<double>* extra = nullptr;     // (NYEARS, N) or (N)
};

struct Summary {
  size_t nv = 0;
  std::vector<double> P;  // (NYEARS, nv)
  double frac[3], any[3];
  int64_t n10[3], n50[3];
  double any_median_year;
  std::vector<double> t50, t10;
  Json scalars() const;  // the non-array entries in the order of the Python dict
  Json pick(const std::vector<std::string>& keys) const;
  double get(const std::string& k) const;
  std::vector<double> last_row_full(const std::vector<char>& valid) const;  // P[-1] on all transects, NaN outside
};

double ndtri(double p);  // scipy.special.ndtri, bitwise

class SeaLevel {  // thread-safe climate.rise with scipy's norm.ppf
 public:
  SeaLevel();
  Nd<double> rise(const std::string& station, const std::string& scenario, const std::vector<double>& years,
                  const std::vector<double>& u, double base = 2021.0);
 private:
  Climate cl_;
  std::mutex mu_;
};
SeaLevel& sea_level();

std::vector<double> years_mid();  // YEARS + 0.5

class Vuln {
 public:
  Vuln();
  int N;
  std::vector<double> W0, S;
  std::vector<char> valid;
  Json width_json;
  const Nd<float>& ens(const std::string& name);
  // first lost year index per member and transect (NYEARS = never)
  Nd<int16_t> first_loss(const Nd<float>& smin, const LossOpt& o) const;
  Summary summary(const Nd<int16_t>& first) const;

 private:
  std::map<std::string, Nd<float>> ens_;
  std::mutex mu_;
};

// measures.py
double diffusivity(double kappa);  // [m2/yr], ERA5 record of the calibration site
// The fill of year k is evaluated at year fraction `when` (0.5: mid-year, as the reference; 1.0: end of the year,
// where a decaying fill is smallest, so that adding it to the annual minimum shoreline does not overstate it).
Nd<double> nourishment(int N, const std::vector<char>& zone, double X, int start, int every, double D,
                       double decay = 0.0, double when = 0.5);  // decay [1/yr]: uniform loss rate (sensitivity runs)
// mean linearised cross-shore relaxation rate a c sqrt(E) [1/yr] of a shoreline perturbation, for one branch rate c
double xs_relax_rate(double a, double c);

}  // namespace coast::proj

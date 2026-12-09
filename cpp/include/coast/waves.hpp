// Wave forcing of the shoreline model from the ERA5 wave reanalysis (port of calibration/forcing.py).
// Deep-water Hs, Tp and direction -> breaker height and angle by Snell's law and energy-flux conservation over
// straight parallel contours (linear theory, shallow-water celerity at breaking).
#pragma once
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace coast {

constexpr double G_ACC = 9.81;

// hours since 1970-01-01T00 for a "YYYY-MM-DD[THH[:MM[:SS]]]" string
int64_t parse_hours(const std::string& s);
// days since 1970-01-01 of a civil date
int64_t days_from_civil(int64_t y, unsigned m, unsigned d);
void civil_from_days(int64_t z, int& y, unsigned& m, unsigned& d);

struct WaveRecord {          // hourly offshore record
  std::vector<int64_t> time;  // hours since epoch
  std::vector<double> H0, T, dir;  // T = peak period, gaps filled with 1.2 x mean period
};
WaveRecord read_wave_csv(const std::string& csv, int64_t start_hour = std::numeric_limits<int64_t>::min());

// numpy's float remainder (result has the sign of the divisor)
double py_mod(double a, double b);

// breaker height [m] and angle [rad] (forcing.breaking)
void breaking(const double* H0, const double* T, const double* a0, size_t n, double* Hb, double* ab, int iters = 30);

struct ModelForcing {
  std::vector<int64_t> time;  // start of each forcing step, hours since epoch
  std::vector<double> E, phi, H0, T;
};
// forcing.load: 3-hourly forcing for a beach with the given seaward normal azimuth [deg]
ModelForcing load_forcing(const WaveRecord& w, double normal_az, double dtf = 3.0);
ModelForcing load_forcing(const std::string& csv, double normal_az, double dtf = 3.0,
                          int64_t start_hour = std::numeric_limits<int64_t>::min());

// wave angle [deg] at a given depth (linear dispersion + Snell), energy-weighted over 3 h, plus delta0
// (struct_mangsang.Setup.tip_angle without the cut to wave years)
std::vector<double> depth_angle_series(const WaveRecord& w, double normal_az, double depth, double delta0);

// wave-angle offset [deg] for zero net longshore drift: argmin over a grid of 4001 values in [-20, 20] deg of
// |sum E^1.25 sin 2(phi + d)| (hindcast.Site.delta0)
double zero_drift_offset(const std::vector<double>& E, const std::vector<double>& phi);

}  // namespace coast

// Alongshore reaction-diffusion shoreline model (C++ port of code/coastpde.py, code/coastshelter.py,
// projection/struct_core.py and projection/ens_core.py).
//
// State   S(y,t): shoreline position [m], seaward positive, y in (0,L) on a pocket beach.
// Model   dS/dt = -(1/Dc) dQ/dy + c(+/-) sqrt(E) (E - a (S + B(t)) - b) - dB/dt
//         Q     = kappa E^(5/4) sin 2(phi - arctan S_y),   Q = 0 at y = 0, L
// Forcing E(t) = Hs^2/16 [m^2], phi(t) breaker angle [rad]. Time unit: hour.
//
// The arithmetic follows the numba code operation by operation; build with -ffp-contract=off so that the results
// agree bit for bit with the former implementation.
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "coast/json.hpp"
#include "coast/ndarray.hpp"

namespace coast {

constexpr double HOURS_PER_YEAR = 8766.0;
constexpr int STEPS_PER_DAY = 8;
constexpr double PI = 3.141592653589793;
constexpr double D2R = PI / 180.0;
constexpr double GAMMA_B = 0.78;

// Ordered parameter dictionary (keeps the key order of the Python dict for params.json).
struct Params {
  std::vector<std::pair<std::string, double>> kv;
  double& operator[](const std::string& k);
  double at(const std::string& k) const;
  bool has(const std::string& k) const;
  Json to_json() const;
  static Params from_json(const Json& j);
  static Params defaults();  // coastpde.DEFAULT
};

using WaveVec = std::array<double, 16>;
WaveVec wave_vector(const Params& p);

struct Forcing {
  std::vector<double> E, phi;
  std::vector<std::array<double, 4>> cat;  // t0 [h], Hp [m], tau [h], direction [rad]
};

// coastpde.make_forcing; rate_fac/int_fac may be nullptr (all ones)
Forcing make_forcing(int nsteps, double dtf, uint32_t seed, const WaveVec& w, const double* rate_fac,
                     const double* int_fac, double t_offset);

struct Coefs {  // cross-shore and transport coefficients
  double Dc, kappa, a, b, c_ero, c_acc;
};

int step_block(double* S, double* Q, int N, double E, double phi, double B, double dB, double dtf, double dy,
               const Coefs& c, double cfl);

// snapshots every `every` steps: (nsteps/every, N)
Nd<double> solve_single(const std::vector<double>& S0, const std::vector<double>& E, const std::vector<double>& phi,
                        const std::vector<double>& Barr, double dtf, double dy, const Coefs& c, double cfl, int every);

struct EnsembleOut {
  Nd<float> mean, smin, amp1, field0;
  Nd<int16_t> imin;
};
// coastpde.run_ensemble (Bruun frame, daily diagnostics)
EnsembleOut run_ensemble(int M, int nyears, int spin_years, int seed0, int N, double L, const Coefs& c, double dtf,
                         const WaveVec& w, const std::vector<double>& rate_fac_y, const std::vector<double>& int_fac_y,
                         double cfl);

// ---------------------------------------------------------------- sheltering by end structures (coastshelter)
double kd_of_delta(double delta_deg, bool smooth);
double tip_angle(double E, double phi, double ell, double tan_beta);
void kd_profile(double* Kd, int N, double E, double phi, const double* psi0, const double* psiL, double ell,
                double tan_beta, int mode);
void ray_angles(int N, double L, double ell, std::vector<double>& psi0, std::vector<double>& psiL);
int step_block_sh(double* S, double* Q, const double* Kd, int N, double E, double phi, double B, double dB, double dtf,
                  double dy, const Coefs& c, double cfl, double eps2);
Nd<double> solve_single_sh(const std::vector<double>& S0, const std::vector<double>& E, const std::vector<double>& phi,
                           const std::vector<double>& Barr, double dtf, double dy, const Coefs& c, double cfl, int every,
                           double ell, double tan_beta, int mode, double eps2);

struct EnsembleShOut {
  Nd<float> mean, smin;
  Nd<int16_t> imin;
  Nd<double> prof, prof2;
};
EnsembleShOut run_ensemble_sh(int M, int nyears, int spin_years, int seed0, int N, double L, const Coefs& c, double dtf,
                              const WaveVec& w, double cfl, double ell, double tan_beta, int mode, double eps2);

// ---------------------------------------------------------------- re-ordered wave years (ens_core)
struct YearEnsembleOut {
  Nd<float> smin, smean;  // (M, years recorded, N)
};
// Ey, Py: (wave years, steps per year); order: (M, total years)
YearEnsembleOut year_ensemble(const Nd<double>& Ey, const Nd<double>& Py, const Nd<int64_t>& order, int N, double dy,
                              const Coefs& c, double dtf, int nspin);

// ---------------------------------------------------------------- structures (struct_core)
struct Structure {
  int type;        // 0 breakwater tip, 1 groyne, 2 detached breakwater
  double y1, y2, X, Kt;
  int depth_index;
};
// K for every wave year, step and cell: (nwy, ns, N); TH: (depths, nwy, ns) tip angles [deg]
Nd<float> ktable(const Nd<double>& Ey, const Nd<double>& Py, const Nd<double>& TH, const std::vector<Structure>& st,
                 int N, double dy, double tan_beta, int rule);

void step_struct(double* S, double* Q, const double* Kd, int N, double E, double phi, double dtf, double dy,
                 double Dc, double kappa, double a, const double* barr, double ce, double ca, double cfl, double eps2,
                 const std::vector<int64_t>& gface, const std::vector<double>& glen, double tan_beta);

struct StructEnsembleOut {
  Nd<float> smin, smean;  // (M, years or 1, N)
  Nd<double> Send;        // (M, N)
};
StructEnsembleOut struct_ensemble(const Nd<double>& Ey, const Nd<double>& Py, const Nd<float>& KA, const Nd<float>& KB,
                                  const Nd<int64_t>& order, const Nd<double>& S0, int kswitch, double dy, double Dc,
                                  double kappa, double a, const std::vector<double>& bA, const std::vector<double>& bB,
                                  double ce, double ca, double dtf, double eps2, const std::vector<int64_t>& gfA,
                                  const std::vector<double>& glA, const std::vector<int64_t>& gfB,
                                  const std::vector<double>& glB, double tan_beta, bool store);

std::vector<double> xs_mean(const Nd<double>& Ey, const Nd<float>& K, double a, double b, double ce, double ca,
                            double dtf, int passes);

// ---------------------------------------------------------------- sea level helpers of coastpde
std::vector<double> temperature_path(const std::vector<double>& years, double T_start, double T_end);
// returns (B, eta)
std::pair<std::vector<double>, std::vector<double>> bruun_offset(const std::vector<double>& t_years,
                                                                 const std::vector<double>& T, double alpha,
                                                                 double T_ref, double tan_beta);

}  // namespace coast

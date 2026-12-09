// Analytic approximations for the linearised shoreline model (C++ port of code/analytic.py,
// see theory/first_passage_derivation.md).
//
// Notation (Bruun frame, centred b):
//   A(t)   alongshore-mean shoreline (obeys the ODE)
//   R(t)   end displacement relative to the mean:  S(0,t) = A + R,  S(L,t) = A - R
//   storm  Gaussian energy pulse  E_s = Ep exp(-z^2/2), z = (t-t0)/tau, direction theta
//
// Random numbers: numpy's Generator (default_rng) is replaced by coast::Pcg64. Its uniform stream is numpy's, but
// normal and exponential variates are not numpy's ziggurat values, so Monte Carlo results agree with the Python
// version only within their sampling error.
#pragma once
#include <functional>
#include <vector>

#include "coast/linalg.hpp"
#include "coast/model.hpp"
#include "coast/ndarray.hpp"
#include "coast/rng.hpp"

namespace coast::code::an {

double Phi(double x);  // standard normal cdf

// ---------------------------------------------------------------- storm integrals
// excess storm integral  int [(E_s + eb)^q - eb^q] dt = tau eb^q F_q(Ep/eb), q in {0.5, 1.25, 1.5}
double J(double q, double Ep, double tau, double eb);
// leading closed form without background: int E_s^q dt = Ep^q tau sqrt(2 pi / q)
double I(double q, double Ep, double tau);
// int (E_s + eb)^(1/4) E_s dt
double J_force(double Ep, double tau, double eb);

struct StormResponse {
  double K;     // relaxation exponent of the mean mode over the storm
  double Jm;    // drop of the mean mode for a beach at A = 0 [m]
  double G;     // end-wall displacement per unit breaker angle [m/rad]
  double tauD;  // diffusion clock of the storm [m^2]
};
StormResponse storm_response(const Params& p, double b, double Ep, double tau, double eb);

struct Background {
  double eb, g0, k;  // mean energy, drift at A = 0, relaxation rate
};
Background background(const Params& p, double b, double season);

// storm peak energies Ep = Hp^2/16 and widths tau (exponential(n) then random(n), as numpy)
void sample_storms(const Params& p, size_t n, Pcg64& rng, std::vector<double>& Ep, std::vector<double>& tau);

// ---------------------------------------------------------------- mean mode (jump-linear moment equations)
struct PhaseMoments {
  std::vector<double> ph, m, v;
};
PhaseMoments mean_mode_moments(const Params& p, double b, int nphase = 73, size_t nsamp = 200000, uint64_t seed = 1);

// annual rate [1/yr] at which a storm drives an end cell below -barrier (mR, vR may be empty)
std::vector<double> hazard(const Params& p, double b, double dy, const std::vector<double>& barrier,
                           const std::vector<double>& mA, const std::vector<double>& vA,
                           const std::vector<double>& mR = {}, const std::vector<double>& vR = {},
                           size_t nsamp = 40000, uint64_t seed = 2);

// exp(-int_0^t Lambda(b(s)) ds) for a slowly moving barrier b(t)
std::vector<double> survival(const std::vector<double>& t, const std::vector<double>& barrier_t,
                             const std::function<double(double)>& haz);

// ---------------------------------------------------------------- simulation helper
struct Series {
  Nd<float> mean, s0, sN;  // (M, nrec)
  Nd<double> cats;         // (M, ncmax, 4), NaN padded
};
Series run_series(int M, int nyears, int spin_years, int seed0, int N, double L, const Coefs& c, double dtf,
                  const WaveVec& w, double cfl);

// ---------------------------------------------------------------- modal closure (mean mode + odd cosine modes)
struct Modes {
  std::vector<int> n;
  std::vector<double> lam, wgt;
};
Modes modes(const Params& p);

// affine storm map x+ = d * x- - theta * g - J e_A for x = (A, a_1, a_3, ...); d, g: (nsamp, 1+m)
struct StormMap {
  Mat d, g;
  std::vector<double> Jm;
};
StormMap storm_map(const Params& p, double b, const std::vector<double>& Ep, const std::vector<double>& tau, double eb);

// numpy.polynomial.hermite_e.hermegauss (nodes and weights for exp(-x^2/2))
void hermegauss(int deg, std::vector<double>& x, std::vector<double>& w);
// the same with the weights normalised to sum 1 (analytic._gh)
void gh(std::vector<double>& x, std::vector<double>& w, int nq = 40);

// seasonal coefficients of the moment equations
struct Coef {
  std::vector<double> mu, F;
  Mat Q;
  double lam_s;
  std::vector<double> md;
  Mat mdd;
  std::vector<double> mu_u;
  Mat mdu, muu;
  double j3[4];
  Mat Goff;  // used by the sheltered closure only (empty here)
};
void moment_coefs(const Params& p, double b, std::vector<double>& co, std::vector<Coef>& coef, int nphase = 24,
                  size_t nsamp = 20000, uint64_t seed = 3);
void advance_phase(const Coef& cf, std::vector<double>& m, Mat& P, double& T3, double dt, int nsub = 40);

struct ModalMoments {
  std::vector<double> co;
  std::vector<Coef> coef;
  Mat ms;               // (nphase, nm)
  std::vector<Mat> Cs;  // nphase x (nm, nm)
  std::vector<double> skew;
};
ModalMoments modal_moments(const Params& p, double b, int nphase = 24, size_t nsamp = 20000, uint64_t seed = 3,
                           int ncycle = 40);

std::vector<double> hazard_modal(const Params& p, double b, const std::vector<double>& barrier, const ModalMoments& mm,
                                 bool use_skew = true, size_t nsamp = 300000, uint64_t seed = 4,
                                 bool downcross = false, std::vector<double>* samples = nullptr);

// ---------------------------------------------------------------- clustering of down-crossings
double wh(double z, double gam);  // Wilson-Hilferty map to a unit-variance Pearson-III variable

struct ClumpResult {
  std::vector<double> nu, L0;
};
ClumpResult clump_excess(const Params& p, double b, const std::vector<double>& barriers, const ModalMoments& mm,
                         bool use_skew = true, double years_fwd = 1.5, size_t nsamp = 300000, size_t nfw = 40000,
                         uint64_t seed = 5, int stride = 2, int min_cond = 60, int sub = 1);

// interpolant of nu(b), held constant outside the range where it could be computed (negative values -> 0)
std::function<double(double)> clump_fn(const std::vector<double>& barriers, const std::vector<double>& nu);

// ---------------------------------------------------------------- first crossings
struct FreshExcess {
  std::vector<double> kappa, nbar, inv1pn, L0;
};
FreshExcess fresh_excess(const Params& p, double b, const std::vector<double>& barriers, const ModalMoments& mm,
                         double years_back = 1.5, size_t nsamp = 300000, size_t nfw = 20000, uint64_t seed = 5,
                         int stride = 2, int min_cond = 60, int sub = 3, int nbin = 5, int per_bin = 60);

struct FreshState {
  std::vector<double> f, one_step, mean_A, sd_A, err, nshrink;
};
FreshState fresh_state_rate(const Params& p, double b, const std::vector<double>& barriers, const ModalMoments& mm,
                            double years_fwd = 3.0, size_t nsamp = 120000, uint64_t seed = 5, int sub = 3,
                            int min_cond = 30, int nit = 40, double damp = 0.5, double tol = 2e-4, bool verbose = false);

}  // namespace coast::code::an

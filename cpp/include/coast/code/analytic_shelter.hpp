// Analytic approximations for the sheltered shoreline model (C++ port of code/analytic_shelter.py,
// see theory/sheltered_first_passage.md).
//
// Generalises analytic to an alongshore-varying wave field:
//   * modes   = eigenvectors of the finite-volume operator  -d/dy( K0^(5/2) d/dy )  with no-flux ends
//   * forcing = flat-beach rate f(y; E, phi) evaluated at the actual wave angle; between storms it is replaced
//               by its average over the angle plus an equivalent linear gain (statistical linearisation)
//   * storms  = Poisson affine maps  x+ = d * x- + u(Hp, tau, theta_s)  in mode coordinates (direct quadrature)
//   * between storms: averaged drift with mode coupling through the alongshore-varying relaxation rate
//   * first passage = down-crossing of the alongshore minimum  min_y S(y)
// With mode = 0 (no sheltering) the modes are the cosine modes and the theory reduces to analytic.
//
// Random numbers: see analytic.hpp. The storm draws of hazard() and clump_excess() use one Pcg64 stream per
// seasonal phase (seed, batch and phase combined), so that the phases can be sampled in parallel.
#pragma once
#include <vector>

#include "coast/code/analytic.hpp"
#include "coast/linalg.hpp"
#include "coast/model.hpp"
#include "coast/ndarray.hpp"

namespace coast::code::ash {

double kd_np(double delta, bool smooth);  // coastshelter.kd_of_delta

struct StormTable {
  std::vector<double> hp, tau, thg;
  Nd<double> d;  // (nhp, ntau, nm)
  Nd<double> u;  // (nhp, ntau, nth, nm)
};

struct Coef {  // seasonal coefficients of the coupled moment equations
  std::vector<double> mu, F;
  Mat Q;
  double lam_s;
  std::vector<double> md;
  Mat mdd;
  std::vector<double> mu_u;
  Mat mdu, muu;
  double j3[4];
  Mat Goff;
};

struct Draws {  // storm draws of one seasonal phase
  size_t n = 0;
  std::vector<double> Z, d, u;  // (n, nm) each
  double lam = 0.0;             // storm rate [1/yr]
};

struct CrossOut {
  std::vector<double> Mpre, Mpost;  // alongshore minimum before and after the storm
  std::vector<int> imin;            // its cell after the storm
  Mat x1;                           // post-storm state (if requested)
};

class Sheltered {
 public:
  // mode: 0 none, 1 both structures, 3 both, smoothed
  Sheltered(const Params& p, double b, int mode, double ell, double eps2, int nm = -1);

  Params p;
  double b, ell, eps2, L, dy;
  int mode, N, nm;
  std::vector<double> psi0, psiL, K0, lam;
  Mat V;  // (N, nm); x = V^T S, x_0 = sqrt(N) * mean

  // wave field and forcing on a straight beach (at S = 0)
  void K(double E, double phi, double* out) const;
  double D(double E) const { return 2.0 * p.at("kappa") / p.at("Dc") * std::pow(E, 1.25); }
  void force(double E, double phi, double* out) const;
  void relax(double E, double* out) const;

  StormTable storm_table(double eb, double thb = 0.0, int nhp = 28, int ntau = 9, int nth = 19, int nz = 81,
                         double th_max = 18.0) const;
  // linear interpolation of the table at one sample; d, u: nm values
  static void interp(const StormTable& tab, double hp_s, double tau_s, double th_s, double* d, double* u);
  void sample_storms(size_t n, Pcg64& rng, std::vector<double>& hp, std::vector<double>& tau) const;

  // moment equations
  std::vector<double> co;
  std::vector<Coef> coef;
  struct Tab { StormTable tab; double thb, sig_s, lam_y; };
  std::vector<Tab> tabs;
  void coefs(int nphase = 24, size_t nsamp = 20000, uint64_t seed = 3);
  static void advance(const Coef& cf, std::vector<double>& m, Mat& P, double& T3, double dt, int nsub = 40);
  Mat ms;
  std::vector<Mat> Cs;
  std::vector<double> skew;
  void moments(int ncycle = 40);
  // annual-mean shoreline profile and its standard deviation (seasonal cycle included)
  void profile(std::vector<double>& mean, std::vector<double>& sd) const;

  // storm crossings
  Draws draw_phase(int i, size_t nsamp, Pcg64& rng) const;
  CrossOut cross(const Draws& dr, const std::vector<double>& m, const Mat& C, const double* gam, size_t n,
                 bool keep_x1) const;
  // season-mean down-crossing rate [1/yr] of -barrier by the alongshore minimum, and (loc_barriers) the rate per cell
  std::vector<double> hazard(const std::vector<double>& barrier, const std::vector<double>& loc_barriers, Nd<double>* loc,
                             size_t nsamp = 200000, uint64_t seed = 4, bool use_skew = true, int nrep = 1) const;
  // expected excess number nu(b) of later down-crossings after a down-crossing; returns nu and the mean rate
  an::ClumpResult clump_excess(const std::vector<double>& barriers, double years_fwd = 1.5, size_t nsamp = 200000,
                               size_t nfw = 20000, uint64_t seed = 5, int stride = 3, int min_cond = 60,
                               int sub = 3) const;

 private:
  std::vector<double> VT_;  // V transposed (nm, N), for fast products
};

}  // namespace coast::code::ash

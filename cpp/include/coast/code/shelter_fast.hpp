// Faster equivalents of the sheltered solvers of the core (coast::step_block_sh, solve_single_sh, run_ensemble_sh).
// The factors that depend only on the wave field of a forcing step (K_d^0.38, K_d^2.5, dH/dy, sqrt(E_loc)) are
// evaluated once per forcing step instead of once per explicit sub-step. Every operation is the same as in the core,
// so the results are bit-identical (checked by code_run_shelter --check-fast).
#pragma once
#include <vector>

#include "coast/model.hpp"

namespace coast::code {

struct ShelterStepper {
  int N;
  double dy, cfl, eps2;
  Coefs c;
  std::vector<double> Q, dH, pa, qa, El, sEl;
  ShelterStepper(int N_, double dy_, const Coefs& c_, double cfl_, double eps2_);
  // = step_block_sh(S, Q, Kd, N, E, phi, B, dB, dtf, dy, c, cfl, eps2)
  int step(double* S, const double* Kd, double E, double phi, double B, double dB, double dtf);
};

Nd<double> solve_single_sh_fast(const std::vector<double>& S0, const std::vector<double>& E,
                                const std::vector<double>& phi, const std::vector<double>& Barr, double dtf, double dy,
                                const Coefs& c, double cfl, int every, double ell, double tan_beta, int mode,
                                double eps2);

EnsembleShOut run_ensemble_sh_fast(int M, int nyears, int spin_years, int seed0, int N, double L, const Coefs& c,
                                   double dtf, const WaveVec& w, double cfl, double ell, double tan_beta, int mode,
                                   double eps2);

}  // namespace coast::code

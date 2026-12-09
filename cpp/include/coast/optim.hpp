// Optimisers of the calibration (replacing scipy.optimize):
//   nelder_mead            : scipy's Nelder-Mead (standard coefficients, initial simplex +5 %, xatol/fatol test)
//   differential_evolution : scipy's 'best1bin' with dithered mutation (0.5, 1), recombination 0.7, deferred
//                            updating (the whole trial population is evaluated in parallel with TBB), Sobol-like
//                            initialisation replaced by a seeded Latin hypercube, convergence when
//                            std(energies) <= tol * |mean(energies)|.
// The search is the same; the random streams differ from scipy, so results agree to the flatness of the cost.
#pragma once
#include <cstdint>
#include <functional>
#include <vector>

namespace coast {

using Objective = std::function<double(const std::vector<double>&)>;

struct OptResult {
  std::vector<double> x;
  double fun = 0.0;
  int nfev = 0;
};

OptResult nelder_mead(const Objective& f, std::vector<double> x0, int maxfev, double xatol, double fatol);

struct DEOptions {
  int popsize = 15;
  int maxiter = 1000;
  double tol = 0.01;
  double atol = 0.0;
  double mut_lo = 0.5, mut_hi = 1.0;
  double recombination = 0.7;
  uint64_t seed = 1;
  const std::vector<double>* x0 = nullptr;  // optional member of the initial population
  bool parallel = true;
};
OptResult differential_evolution(const Objective& f, const std::vector<double>& lo, const std::vector<double>& hi,
                                 const DEOptions& opt);

}  // namespace coast

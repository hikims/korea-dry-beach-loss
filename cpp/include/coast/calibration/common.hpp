// Shared pieces of the calibration drivers: optimisation recipes and skill scores (calibrate.py, uncertainty.py,
// twin.py, placebo.py).
#pragma once
#include <functional>
#include <string>
#include <vector>

#include "coast/calibration/site.hpp"
#include "coast/json.hpp"
#include "coast/optim.hpp"

namespace coast::cal {

// population size argument that gives the population scipy uses with init="sobol" (next power of two of popsize*d)
int sobol_popsize(int popsize, int d);

// differential evolution (best1bin, deferred updating, TBB-parallel population) over the first d bounds
OptResult de_fit(const Objective& f, int d, int popsize, int maxiter, double tol, uint64_t seed,
                 const std::vector<double>* x0 = nullptr);

// calibrate.scores: skill of a prediction on the scenes selected by mask
Json scores(const Site& S, const Mat2& pred, const std::vector<uint8_t>& mask, const std::vector<double>& off);

// calibrate.baselines: regressions without the dynamic model
struct Baseline {
  std::string name;
  Mat2 pred;
  Linear lin;
};
std::vector<Baseline> baselines(const Site& S, const std::vector<uint8_t>& mask_fit, const std::vector<double>* weights = nullptr);

Json beta_json(const Linear& lin);
Json floats(const std::vector<double>& v);

}  // namespace coast::cal

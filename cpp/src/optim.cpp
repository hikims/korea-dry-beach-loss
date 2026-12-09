#include "coast/optim.hpp"

#include <tbb/parallel_for.h>

#include <algorithm>
#include <cmath>
#include <numeric>

#include "coast/rng.hpp"

namespace coast {

OptResult nelder_mead(const Objective& f, std::vector<double> x0, int maxfev, double xatol, double fatol) {
  const size_t n = x0.size();
  const double rho = 1, chi = 2, psi = 0.5, sigma = 0.5;
  std::vector<std::vector<double>> sim(n + 1, x0);
  for (size_t k = 0; k < n; ++k) sim[k + 1][k] = x0[k] != 0 ? (1 + 0.05) * x0[k] : 0.00025;
  std::vector<double> fs(n + 1);
  int nfev = 0;
  for (size_t k = 0; k <= n; ++k) { fs[k] = f(sim[k]); ++nfev; }
  auto order = [&]() {
    std::vector<size_t> idx(n + 1);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return fs[a] < fs[b]; });
    auto s2 = sim;
    auto f2 = fs;
    for (size_t k = 0; k <= n; ++k) { sim[k] = s2[idx[k]]; fs[k] = f2[idx[k]]; }
  };
  order();
  const int maxiter = 200 * int(n);
  int it = 1;
  while (nfev < maxfev && it < maxiter) {
    double dx = 0.0, df = 0.0;
    for (size_t k = 1; k <= n; ++k) {
      df = std::max(df, std::abs(fs[0] - fs[k]));
      for (size_t j = 0; j < n; ++j) dx = std::max(dx, std::abs(sim[k][j] - sim[0][j]));
    }
    if (dx <= xatol && df <= fatol) break;
    std::vector<double> xbar(n, 0.0);
    for (size_t k = 0; k < n; ++k)
      for (size_t j = 0; j < n; ++j) xbar[j] += sim[k][j] / double(n);
    auto lin = [&](double a, const std::vector<double>& w) {
      std::vector<double> x(n);
      for (size_t j = 0; j < n; ++j) x[j] = (1 + a) * xbar[j] - a * w[j];
      return x;
    };
    auto xr = lin(rho, sim[n]);
    double fr = f(xr); ++nfev;
    bool shrink = false;
    if (fr < fs[0]) {
      auto xe = lin(rho * chi, sim[n]);
      double fe = f(xe); ++nfev;
      if (fe < fr) { sim[n] = xe; fs[n] = fe; }
      else { sim[n] = xr; fs[n] = fr; }
    } else if (fr < fs[n - 1]) {
      sim[n] = xr; fs[n] = fr;
    } else if (fr < fs[n]) {
      auto xc = lin(psi * rho, sim[n]);
      double fc = f(xc); ++nfev;
      if (fc <= fr) { sim[n] = xc; fs[n] = fc; }
      else shrink = true;
    } else {
      auto xcc = lin(-psi, sim[n]);
      double fcc = f(xcc); ++nfev;
      if (fcc < fs[n]) { sim[n] = xcc; fs[n] = fcc; }
      else shrink = true;
    }
    if (shrink) {
      for (size_t k = 1; k <= n; ++k) {
        for (size_t j = 0; j < n; ++j) sim[k][j] = sim[0][j] + sigma * (sim[k][j] - sim[0][j]);
        fs[k] = f(sim[k]); ++nfev;
      }
    }
    order();
    ++it;
  }
  return {sim[0], fs[0], nfev};
}

OptResult differential_evolution(const Objective& f, const std::vector<double>& lo, const std::vector<double>& hi,
                                 const DEOptions& opt) {
  const size_t d = lo.size();
  const size_t np = std::max<size_t>(5, size_t(opt.popsize) * d);
  Pcg64 rng(opt.seed);
  // population in the unit cube (Latin hypercube)
  std::vector<std::vector<double>> pop(np, std::vector<double>(d));
  for (size_t j = 0; j < d; ++j) {
    std::vector<size_t> perm(np);
    std::iota(perm.begin(), perm.end(), 0);
    for (size_t i = np - 1; i > 0; --i) std::swap(perm[i], perm[rng.integers(0, i + 1)]);
    for (size_t i = 0; i < np; ++i) pop[i][j] = (perm[i] + rng.random()) / double(np);
  }
  auto scale = [&](const std::vector<double>& u) {
    std::vector<double> x(d);
    for (size_t j = 0; j < d; ++j) x[j] = lo[j] + u[j] * (hi[j] - lo[j]);
    return x;
  };
  if (opt.x0) {
    for (size_t j = 0; j < d; ++j) pop[0][j] = ((*opt.x0)[j] - lo[j]) / (hi[j] - lo[j]);
  }
  std::vector<double> en(np);
  auto eval_all = [&](const std::vector<std::vector<double>>& P, std::vector<double>& E) {
    if (opt.parallel)
      tbb::parallel_for(size_t(0), P.size(), [&](size_t i) { E[i] = f(scale(P[i])); });
    else
      for (size_t i = 0; i < P.size(); ++i) E[i] = f(scale(P[i]));
  };
  eval_all(pop, en);
  int nfev = (int)np;
  auto best_idx = [&]() { return size_t(std::min_element(en.begin(), en.end()) - en.begin()); };
  for (int it = 0; it < opt.maxiter; ++it) {
    const size_t b = best_idx();
    const double F = opt.mut_lo + rng.random() * (opt.mut_hi - opt.mut_lo);
    std::vector<std::vector<double>> trial(np, std::vector<double>(d));
    for (size_t i = 0; i < np; ++i) {
      size_t r1, r2;
      do r1 = rng.integers(0, np); while (r1 == i);
      do r2 = rng.integers(0, np); while (r2 == i || r2 == r1);
      const size_t jr = rng.integers(0, d);
      for (size_t j = 0; j < d; ++j) {
        double v = pop[i][j];
        if (j == jr || rng.random() < opt.recombination) v = pop[b][j] + F * (pop[r1][j] - pop[r2][j]);
        if (v < 0.0 || v > 1.0) v = rng.random();
        trial[i][j] = v;
      }
    }
    std::vector<double> et(np);
    eval_all(trial, et);
    nfev += (int)np;
    for (size_t i = 0; i < np; ++i)
      if (et[i] <= en[i]) { pop[i] = trial[i]; en[i] = et[i]; }
    double mean = 0.0;
    for (auto e : en) mean += e / double(np);
    double var = 0.0;
    for (auto e : en) var += (e - mean) * (e - mean) / double(np);
    if (std::sqrt(var) <= opt.atol + opt.tol * std::abs(mean)) break;
  }
  const size_t b = best_idx();
  return {scale(pop[b]), en[b], nfev};
}

}  // namespace coast

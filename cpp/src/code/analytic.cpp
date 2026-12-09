// C++ port of code/analytic.py (see include/coast/code/analytic.hpp).
#include "coast/code/analytic.hpp"

#include <tbb/parallel_for.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

#include "coast/code/npfun.hpp"
#include "coast/stats.hpp"

namespace coast::code::an {

namespace {
const double SQ2 = std::sqrt(2.0);
const double NaN = std::numeric_limits<double>::quiet_NaN();

double trapz(const std::vector<double>& y, const std::vector<double>& x) {  // np.trapezoid
  std::vector<double> t(y.size() - 1);
  for (size_t i = 0; i + 1 < y.size(); ++i) t[i] = (x[i + 1] - x[i]) * (y[i + 1] + y[i]) / 2.0;
  return np_sum(t);
}

struct Tables {
  std::vector<double> Z, R, logR, F05, F125, F15, FF;
  Tables() {
    Z = linspace(-8.0, 8.0, 1601);
    R = logspace(-2.0, 4.0, 241);
    for (double r : R) logR.push_back(std::log(r));
    std::vector<double> g(Z.size()), y(Z.size());
    for (size_t i = 0; i < Z.size(); ++i) g[i] = std::exp(-0.5 * (Z[i] * Z[i]));
    auto table = [&](double q, std::vector<double>& F) {
      for (double r : R) {
        for (size_t i = 0; i < Z.size(); ++i) y[i] = std::pow(1.0 + r * g[i], q) - 1.0;
        F.push_back(trapz(y, Z));
      }
    };
    table(0.5, F05);
    table(1.25, F125);
    table(1.5, F15);
    for (double r : R) {
      for (size_t i = 0; i < Z.size(); ++i) y[i] = std::pow(1.0 + r * g[i], 0.25) * r * g[i];
      FF.push_back(trapz(y, Z));
    }
  }
};
const Tables& tables() {
  static const Tables t;
  return t;
}

// lower factor F with F F^T = 0.5 (C + C^T) + 1e-9 I (Cholesky, eigen-decomposition if not positive definite)
Mat factor_sym(const Mat& C) {
  const size_t n = C.r;
  Mat Cj(n, n);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) Cj(i, j) = 0.5 * (C(i, j) + C(j, i)) + (i == j ? 1e-9 : 0.0);
  return sqrt_factor(Cj);
}

// number of entries of the sorted vector s that are <= x (searchsorted side='right')
size_t count_le(const std::vector<double>& s, double x) {
  return size_t(std::upper_bound(s.begin(), s.end(), x) - s.begin());
}
}  // namespace

double Phi(double x) { return 0.5 * (1.0 + std::erf(x / SQ2)); }

// ---------------------------------------------------------------- storm integrals
double J(double q, double Ep, double tau, double eb) {
  const Tables& t = tables();
  const std::vector<double>* F = q == 0.5 ? &t.F05 : q == 1.25 ? &t.F125 : q == 1.5 ? &t.F15 : nullptr;
  if (!F) throw std::runtime_error("an::J: q must be 0.5, 1.25 or 1.5");
  const double r = Ep / eb;
  return tau * std::pow(eb, q) * np_interp(std::log(r), t.logR, *F);
}
double I(double q, double Ep, double tau) { return std::pow(Ep, q) * tau * std::sqrt(2.0 * PI / q); }
double J_force(double Ep, double tau, double eb) {
  const Tables& t = tables();
  return tau * std::pow(eb, 1.25) * np_interp(std::log(Ep / eb), t.logR, t.FF);
}

StormResponse storm_response(const Params& p, double b, double Ep, double tau, double eb) {
  const double a = std::abs(p.at("a")), ce = std::abs(p.at("c_ero"));
  StormResponse s;
  s.K = a * ce * J(0.5, Ep, tau, eb);
  s.Jm = ce * (J(1.5, Ep, tau, eb) - b * J(0.5, Ep, tau, eb)) * std::exp(-0.5 * s.K);
  s.tauD = 2.0 * p.at("kappa") / p.at("Dc") * J(1.25, Ep, tau, eb);
  s.G = 2.0 * std::sqrt(s.tauD / PI) * std::exp(-0.5 * s.K);
  return s;
}

// ---------------------------------------------------------------- background statistics
Background background(const Params& p, double b, double season) {
  const double mu = 2.0 * (std::log(p.at("hs_med")) + p.at("hs_seas") * season) - std::log(16.0);
  const double s = 2.0 * p.at("hs_sig");
  const double lb = std::log(b);
  auto mom = [&](double q, bool upper) {  // E[E^q ; E > b] if upper else E[E^q ; E < b]
    const double full = std::exp(q * mu + 0.5 * q * q * s * s);
    const double pu = Phi((mu + q * s * s - lb) / s);
    return full * (upper ? pu : 1.0 - pu);
  };
  const double ce = p.at("c_ero"), ca = p.at("c_acc"), a = std::abs(p.at("a"));
  Background o;
  o.eb = std::exp(mu + 0.5 * s * s);
  o.g0 = ce * (mom(1.5, true) - b * mom(0.5, true)) + ca * (mom(1.5, false) - b * mom(0.5, false));
  o.k = a * (std::abs(ce) * mom(0.5, true) + std::abs(ca) * mom(0.5, false));
  return o;
}

void sample_storms(const Params& p, size_t n, Pcg64& rng, std::vector<double>& Ep, std::vector<double>& tau) {
  Ep.resize(n);
  tau.resize(n);
  const double hs0 = p.at("storm_hs0"), sc = p.at("storm_hs_scale"), hmax = p.at("storm_hs_max");
  const double dmin = p.at("storm_dur_min"), dmax = p.at("storm_dur_max");
  for (size_t i = 0; i < n; ++i) {
    const double hp = std::min(hs0 + sc * rng.exponential(), hmax);
    Ep[i] = hp * hp / 16.0;
  }
  for (size_t i = 0; i < n; ++i) tau[i] = 0.5 * (dmin + (dmax - dmin) * rng.random());
}

PhaseMoments mean_mode_moments(const Params& p, double b, int nphase, size_t nsamp, uint64_t seed) {
  Pcg64 rng(seed);
  std::vector<double> Ep, tau;
  sample_storms(p, nsamp, rng, Ep, tau);
  PhaseMoments o;
  std::vector<double> g0(nphase), k(nphase), lam(nphase), mk(nphase), mJ(nphase), m1k2(nphase), m1kJ(nphase), mJ2(nphase);
  for (int i = 0; i < nphase; ++i) {
    o.ph.push_back((i + 0.5) / nphase * 2.0 * PI);
    const double c = std::cos(o.ph[i]);
    Background bg = background(p, b, c);
    g0[i] = bg.g0;
    k[i] = bg.k;
    std::vector<double> kap(nsamp), Jm(nsamp), t1(nsamp), t2(nsamp), t3(nsamp);
    for (size_t s = 0; s < nsamp; ++s) {
      StormResponse r = storm_response(p, b, Ep[s], tau[s], bg.eb);
      kap[s] = 1.0 - std::exp(-r.K);
      Jm[s] = r.Jm;
      t1[s] = (1 - kap[s]) * (1 - kap[s]);
      t2[s] = (1 - kap[s]) * Jm[s];
      t3[s] = Jm[s] * Jm[s];
    }
    lam[i] = p.at("storm_rate") * (1.0 + p.at("storm_seas") * c) / HOURS_PER_YEAR;
    mk[i] = np_mean(kap);
    mJ[i] = np_mean(Jm);
    m1k2[i] = np_mean(t1);
    m1kJ[i] = np_mean(t2);
    mJ2[i] = np_mean(t3);
  }
  const double dt = HOURS_PER_YEAR / nphase;
  double m = 0.0, q = 25.0;
  o.m.assign(nphase, 0.0);
  std::vector<double> qs(nphase);
  for (int cycle = 0; cycle < 60; ++cycle)
    for (int i = 0; i < nphase; ++i) {
      const int nsub = 20;
      for (int s = 0; s < nsub; ++s) {
        const double dm = g0[i] - k[i] * m - lam[i] * (mk[i] * m + mJ[i]);
        const double dq = 2 * g0[i] * m - 2 * k[i] * q + lam[i] * (q * (m1k2[i] - 1.0) - 2 * m * m1kJ[i] + mJ2[i]);
        m += dt / nsub * dm;
        q += dt / nsub * dq;
      }
      o.m[i] = m;
      qs[i] = q;
    }
  for (int i = 0; i < nphase; ++i) o.v.push_back(qs[i] - o.m[i] * o.m[i]);
  return o;
}

// ---------------------------------------------------------------- first-passage hazard
std::vector<double> hazard(const Params& p, double b, double dy, const std::vector<double>& barrier,
                           const std::vector<double>& mA, const std::vector<double>& vA, const std::vector<double>& mR,
                           const std::vector<double>& vR, size_t nsamp, uint64_t seed) {
  Pcg64 rng(seed);
  const size_t nph = mA.size();
  const double d2r = PI / 180.0;
  std::vector<double> out(barrier.size(), 0.0);
  double wsum = 0.0;
  std::vector<double> Ep, tau, pr(nsamp);
  for (size_t i = 0; i < nph; ++i) {
    const double c = std::cos((i + 0.5) / nph * 2.0 * PI);
    const double eb = background(p, b, c).eb;
    sample_storms(p, nsamp, rng, Ep, tau);
    std::vector<double> K(nsamp), Jm(nsamp), A0(nsamp), mu(nsamp), sd(nsamp);
    std::vector<StormResponse> R(nsamp);
    for (size_t s = 0; s < nsamp; ++s) R[s] = storm_response(p, b, Ep[s], tau[s], eb);
    for (size_t s = 0; s < nsamp; ++s) A0[s] = mA[i] + std::sqrt(vA[i]) * rng.normal();
    for (size_t s = 0; s < nsamp; ++s) {
      const double g = std::max(R[s].G - 0.5 * dy, 0.0);
      double m_ = -p.at("phi_seas") * d2r * c * g;
      double var = std::pow(p.at("phi_storm_sig") * d2r * g, 2);
      if (!mR.empty()) {
        const double d = std::exp(-std::pow(PI / p.at("L"), 2) * R[s].tauD - R[s].K);
        m_ = m_ + mR[i] * d;
        var = var + vR[i] * d * d;
      }
      mu[s] = m_;
      sd[s] = std::sqrt(var) + 1e-12;
    }
    const double lam = p.at("storm_rate") * (1.0 + p.at("storm_seas") * c);
    for (size_t j = 0; j < barrier.size(); ++j) {
      for (size_t s = 0; s < nsamp; ++s) {
        const double x = barrier[j] + A0[s] * std::exp(-R[s].K) - R[s].Jm;  // crossing iff |R_c| > x
        pr[s] = x <= 0.0 ? 1.0 : Phi((-x - mu[s]) / sd[s]) + 1.0 - Phi((x - mu[s]) / sd[s]);
      }
      out[j] += lam * np_mean(pr);
    }
    wsum += 1.0;
  }
  for (auto& x : out) x /= wsum;
  return out;
}

std::vector<double> survival(const std::vector<double>& t, const std::vector<double>& barrier_t,
                             const std::function<double(double)>& haz) {
  std::vector<double> h(t.size()), s(t.size());
  for (size_t i = 0; i < t.size(); ++i) h[i] = haz(barrier_t[i]);
  double c = 0.0;
  s[0] = std::exp(-0.0);
  for (size_t i = 1; i < t.size(); ++i) {
    c += 0.5 * (h[i] + h[i - 1]) * (t[i] - t[i - 1]);
    s[i] = std::exp(-c);
  }
  return s;
}

// ---------------------------------------------------------------- simulation helper
Series run_series(int M, int nyears, int spin_years, int seed0, int N, double L, const Coefs& c, double dtf,
                  const WaveVec& w, double cfl) {
  const int steps_y = int(HOURS_PER_YEAR / dtf);
  const int nspin = spin_years * steps_y, nrec = nyears * steps_y, nsteps = nspin + nrec;
  const double dy = L / N;
  const int ncmax = 40 * (nyears + spin_years) + 100;
  Series o;
  o.mean = Nd<float>({(size_t)M, (size_t)nrec});
  o.s0 = Nd<float>({(size_t)M, (size_t)nrec});
  o.sN = Nd<float>({(size_t)M, (size_t)nrec});
  o.cats = Nd<double>({(size_t)M, (size_t)ncmax, 4}, NaN);
  tbb::parallel_for(0, M, [&](int m) {
    Forcing f = make_forcing(nsteps, dtf, uint32_t(seed0 + m), w, nullptr, nullptr, -nspin * dtf);
    const int nc = std::min((int)f.cat.size(), ncmax);
    for (int i = 0; i < nc; ++i)
      for (int j = 0; j < 4; ++j) o.cats(m, i, j) = f.cat[i][j];
    std::vector<double> S(N, 0.0), Q(N + 1, 0.0);
    for (int n = 0; n < nsteps; ++n) {
      step_block(S.data(), Q.data(), N, f.E[n], f.phi[n], 0.0, 0.0, dtf, dy, c, cfl);
      if (n >= nspin) {
        const int r = n - nspin;
        double sm = 0.0;
        for (int i = 0; i < N; ++i) sm += S[i];
        o.mean(m, r) = float(sm / N);
        o.s0(m, r) = float(S[0]);
        o.sN(m, r) = float(S[N - 1]);
      }
    }
  });
  return o;
}

// ---------------------------------------------------------------- modal closure
Modes modes(const Params& p) {
  const int N = int(p.at("N"));
  const double dy = p.at("L") / N;
  Modes o;
  for (int n = 1; n < N; n += 2) {
    o.n.push_back(n);
    const double s = std::sin(n * PI / (2 * N));
    o.lam.push_back(4.0 / (dy * dy) * (s * s));
    o.wgt.push_back(std::cos(n * PI / (2 * N)));
  }
  return o;
}

StormMap storm_map(const Params& p, double b, const std::vector<double>& Ep, const std::vector<double>& tau, double eb) {
  Modes md = modes(p);
  const size_t ns = Ep.size(), m = md.n.size();
  StormMap o;
  o.d = Mat(ns, m + 1);
  o.g = Mat(ns, m + 1);
  o.Jm.resize(ns);
  for (size_t s = 0; s < ns; ++s) {
    StormResponse r = storm_response(p, b, Ep[s], tau[s], eb);
    const double force = 2.0 * p.at("kappa") / p.at("Dc") * J_force(Ep[s], tau[s], eb);
    o.Jm[s] = r.Jm;
    o.d(s, 0) = std::exp(-r.K);
    o.g(s, 0) = 0.0;
    for (size_t k = 0; k < m; ++k) {
      const double x = md.lam[k] * r.tauD;
      o.d(s, k + 1) = std::exp(-x - r.K);
      o.g(s, k + 1) = 4.0 / p.at("L") * md.wgt[k] * (force * std::exp(-0.5 * r.K)) * (-std::expm1(-x)) / x;
    }
  }
  return o;
}

// numpy.polynomial.hermite_e._normed_hermite_e_n
static double normed_he(double x, int n) {
  if (n == 0) return 1.0 / std::sqrt(std::sqrt(2 * PI));
  double c0 = 0.0, c1 = 1.0 / std::sqrt(std::sqrt(2 * PI)), nd = double(n);
  for (int i = 0; i < n - 1; ++i) {
    const double tmp = c0;
    c0 = -c1 * std::sqrt((nd - 1.0) / nd);
    c1 = tmp + c1 * x * std::sqrt(1.0 / nd);
    nd = nd - 1.0;
  }
  return c0 + c1 * x;
}

void hermegauss(int deg, std::vector<double>& x, std::vector<double>& w) {
  Mat A(deg, deg);  // companion (Jacobi) matrix of the scaled polynomials
  for (int k = 1; k < deg; ++k) A(k - 1, k) = A(k, k - 1) = std::sqrt(double(k));
  Mat V;
  eigh(A, x, V);
  for (int i = 0; i < deg; ++i) {  // one Newton step, as numpy
    const double dy = normed_he(x[i], deg);
    const double df = normed_he(x[i], deg - 1) * std::sqrt(double(deg));
    x[i] -= dy / df;
  }
  std::vector<double> fm(deg);
  double mx = 0.0;
  for (int i = 0; i < deg; ++i) {
    fm[i] = normed_he(x[i], deg - 1);
    mx = std::max(mx, std::abs(fm[i]));
  }
  w.resize(deg);
  for (int i = 0; i < deg; ++i) {
    fm[i] /= mx;
    w[i] = 1.0 / (fm[i] * fm[i]);
  }
  std::vector<double> w2(deg), x2(deg);
  for (int i = 0; i < deg; ++i) {
    w2[i] = (w[i] + w[deg - 1 - i]) / 2;
    x2[i] = (x[i] - x[deg - 1 - i]) / 2;
  }
  const double s = np_sum(w2);
  for (int i = 0; i < deg; ++i) w2[i] *= std::sqrt(2 * PI) / s;
  x = x2;
  w = w2;
}

void gh(std::vector<double>& x, std::vector<double>& w, int nq) {
  hermegauss(nq, x, w);
  const double s = np_sum(w);
  for (auto& v : w) v /= s;
}

void moment_coefs(const Params& p, double b, std::vector<double>& co, std::vector<Coef>& coef, int nphase,
                  size_t nsamp, uint64_t seed) {
  Pcg64 rng(seed);
  Modes md = modes(p);
  const size_t nm = md.n.size() + 1;
  const double d2r = PI / 180.0;
  const double ce = p.at("c_ero"), ca = p.at("c_acc"), L = p.at("L");
  std::vector<double> xq, wq;
  gh(xq, wq);
  const size_t nq = xq.size();
  co.clear();
  coef.clear();
  for (int ip = 0; ip < nphase; ++ip) co.push_back(std::cos((ip + 0.5) / nphase * 2.0 * PI));
  for (double c : co) {
    Background bg = background(p, b, c);
    const double mu_l = 2.0 * (std::log(p.at("hs_med")) + p.at("hs_seas") * c) - std::log(16.0);
    const double s_l = 2.0 * p.at("hs_sig");
    std::vector<double> t1(nq), t2(nq), gq(nq), t3(nq);
    for (size_t i = 0; i < nq; ++i) {
      const double Eq = std::exp(mu_l + s_l * xq[i]);
      t1[i] = wq[i] * std::pow(Eq, 1.25);
      t2[i] = wq[i] * std::pow(Eq, 2.5);
      gq[i] = (Eq > b ? ce : ca) * std::sqrt(Eq) * (Eq - b);
    }
    const double D1 = 2.0 * p.at("kappa") / p.at("Dc") * np_sum(t1);
    const double D2 = std::pow(2.0 * p.at("kappa") / p.at("Dc"), 2) * np_sum(t2);
    for (size_t i = 0; i < nq; ++i) { t1[i] = wq[i] * gq[i] * gq[i]; t3[i] = wq[i] * gq[i]; }
    const double sg = np_sum(t3);
    const double var_g = np_sum(t1) - sg * sg;
    const double thb = p.at("phi_seas") * d2r * c;
    Coef cf;
    cf.mu.push_back(bg.k);
    for (double l : md.lam) cf.mu.push_back(l * D1 + bg.k);
    cf.F.push_back(bg.g0);
    for (double wg : md.wgt) cf.F.push_back(-4.0 / L * wg * D1 * thb);
    const double nu_th = 1.0 / p.at("phi_tau"), nu_E = 1.0 / p.at("hs_tau");
    const double sf2 = D2 * std::pow(p.at("phi_sig") * d2r, 2) + (D2 - D1 * D1) * thb * thb;
    cf.Q = Mat(nm, nm);
    for (size_t i = 1; i < nm; ++i)
      for (size_t j = 1; j < nm; ++j) {
        const double ci = 4.0 / L * md.wgt[i - 1], cj = 4.0 / L * md.wgt[j - 1];
        cf.Q(i, j) = ci * cj * sf2 * (1.0 / (cf.mu[i] + nu_th) + 1.0 / (cf.mu[j] + nu_th));
      }
    cf.Q(0, 0) = 2.0 * var_g / (cf.mu[0] + nu_E);
    std::vector<double> Ep, tau;
    sample_storms(p, nsamp, rng, Ep, tau);
    StormMap sm = storm_map(p, b, Ep, tau, bg.eb);
    const double ths = thb, sig_s = p.at("phi_storm_sig") * d2r;
    cf.lam_s = p.at("storm_rate") * (1.0 + p.at("storm_seas") * c) / HOURS_PER_YEAR;
    const double n = double(nsamp);
    cf.md.assign(nm, 0.0);
    std::vector<double> gm(nm, 0.0), dJ(nm, 0.0), gJ(nm, 0.0);
    Mat dd(nm, nm), dg(nm, nm), gg(nm, nm);
    double mJ = 0, mJ2 = 0, k3[4] = {0, 0, 0, 0};
    for (size_t s = 0; s < nsamp; ++s) {
      const double* d = &sm.d.v[s * nm];
      const double* g = &sm.g.v[s * nm];
      const double Jm = sm.Jm[s];
      for (size_t i = 0; i < nm; ++i) {
        cf.md[i] += d[i];
        gm[i] += g[i];
        dJ[i] += d[i] * Jm;
        gJ[i] += g[i] * Jm;
        for (size_t j = 0; j < nm; ++j) {
          dd(i, j) += d[i] * d[j];
          dg(i, j) += d[i] * g[j];
          gg(i, j) += g[i] * g[j];
        }
      }
      mJ += Jm;
      mJ2 += Jm * Jm;
      const double k1 = d[0];
      k3[0] += k1 * k1 * k1;
      k3[1] += k1 * k1 * Jm;
      k3[2] += k1 * Jm * Jm;
      k3[3] += Jm * Jm * Jm;
    }
    for (size_t i = 0; i < nm; ++i) { cf.md[i] /= n; gm[i] /= n; dJ[i] /= n; gJ[i] /= n; }
    mJ /= n;
    mJ2 /= n;
    for (int q = 0; q < 4; ++q) cf.j3[q] = k3[q] / n;
    cf.mdd = dd * (1.0 / n);
    cf.mu_u.assign(nm, 0.0);
    for (size_t i = 0; i < nm; ++i) cf.mu_u[i] = ths * gm[i] + (i == 0 ? mJ : 0.0);
    cf.mdu = Mat(nm, nm);
    cf.muu = Mat(nm, nm);
    for (size_t i = 0; i < nm; ++i)
      for (size_t j = 0; j < nm; ++j) {
        cf.mdu(i, j) = ths * dg(i, j) / n + (j == 0 ? dJ[i] : 0.0);
        cf.muu(i, j) = (ths * ths + sig_s * sig_s) * gg(i, j) / n +
                       ths * ((j == 0 ? gJ[i] : 0.0) + (i == 0 ? gJ[j] : 0.0)) + (i == 0 && j == 0 ? mJ2 : 0.0);
      }
    coef.push_back(std::move(cf));
  }
}

void advance_phase(const Coef& cf, std::vector<double>& m, Mat& P, double& T3, double dt, int nsub) {
  const size_t nm = m.size();
  const double h = dt / nsub, lam = cf.lam_s;
  std::vector<double> e1(nm), f1(nm);
  Mat e2(nm, nm), f2(nm, nm);
  for (size_t i = 0; i < nm; ++i) {
    const double r1 = cf.mu[i] + lam * (1.0 - cf.md[i]);
    e1[i] = std::exp(-r1 * h);
    f1[i] = -std::expm1(-r1 * h) / r1;
    for (size_t j = 0; j < nm; ++j) {
      const double r2 = cf.mu[i] + cf.mu[j] + lam * (1.0 - cf.mdd(i, j));
      e2(i, j) = std::exp(-r2 * h);
      f2(i, j) = -std::expm1(-r2 * h) / r2;
    }
  }
  const double r3 = 3.0 * cf.mu[0] + lam * (1.0 - cf.j3[0]);
  const double e3 = std::exp(-r3 * h), f3 = -std::expm1(-r3 * h) / r3;
  Mat src(nm, nm);
  for (int it = 0; it < nsub; ++it) {
    const double s3 = 3.0 * cf.F[0] * P(0, 0) + 3.0 * cf.Q(0, 0) * m[0] +
                      lam * (-3.0 * cf.j3[1] * P(0, 0) + 3.0 * cf.j3[2] * m[0] - cf.j3[3]);
    T3 = T3 * e3 + s3 * f3;
    for (size_t i = 0; i < nm; ++i)
      for (size_t j = 0; j < nm; ++j)
        src(i, j) = cf.F[i] * m[j] + m[i] * cf.F[j] + cf.Q(i, j) +
                    lam * (cf.muu(i, j) - m[i] * cf.mdu(i, j) - m[j] * cf.mdu(j, i));
    for (size_t k = 0; k < P.v.size(); ++k) P.v[k] = P.v[k] * e2.v[k] + src.v[k] * f2.v[k];
    for (size_t i = 0; i < nm; ++i) m[i] = m[i] * e1[i] + (cf.F[i] - lam * cf.mu_u[i]) * f1[i];
  }
}

ModalMoments modal_moments(const Params& p, double b, int nphase, size_t nsamp, uint64_t seed, int ncycle) {
  ModalMoments o;
  moment_coefs(p, b, o.co, o.coef, nphase, nsamp, seed);
  const size_t nm = o.coef[0].mu.size();
  const double dt = HOURS_PER_YEAR / nphase;
  std::vector<double> m(nm, 0.0);
  Mat P = Mat::eye(nm);
  double T3 = 0.0;
  o.ms = Mat(nphase, nm);
  o.Cs.assign(nphase, Mat(nm, nm));
  o.skew.assign(nphase, 0.0);
  for (int cyc = 0; cyc < ncycle; ++cyc)
    for (int i = 0; i < nphase; ++i) {
      advance_phase(o.coef[i], m, P, T3, dt);
      for (size_t k = 0; k < nm; ++k) o.ms(i, k) = m[k];
      o.Cs[i] = P - outer(m, m);
      const double vA = o.Cs[i](0, 0);
      o.skew[i] = (T3 - 3.0 * m[0] * vA - m[0] * m[0] * m[0]) / std::pow(vA, 1.5);
    }
  return o;
}

std::vector<double> hazard_modal(const Params& p, double b, const std::vector<double>& barrier, const ModalMoments& mm,
                                 bool use_skew, size_t nsamp, uint64_t seed, bool downcross,
                                 std::vector<double>* samples) {
  Pcg64 rng(seed);
  Modes md = modes(p);
  const double d2r = PI / 180.0;
  const size_t nm = mm.ms.c;
  std::vector<double> out(barrier.size(), 0.0);
  if (samples) samples->clear();
  for (size_t i = 0; i < mm.co.size(); ++i) {
    const double c = mm.co[i];
    const double eb = background(p, b, c).eb;
    std::vector<double> Ep, tau;
    sample_storms(p, nsamp, rng, Ep, tau);
    StormMap sm = storm_map(p, b, Ep, tau, eb);
    Mat C = mm.Cs[i] + Mat::eye(nm, 1e-9);
    Mat Lc;
    if (!cholesky(C, Lc)) throw std::runtime_error("hazard_modal: covariance not positive definite");
    std::vector<double> Z(nsamp * nm);
    for (auto& z : Z) z = rng.normal();
    std::vector<double> ths(nsamp);
    for (auto& t : ths) t = p.at("phi_seas") * d2r * c + p.at("phi_storm_sig") * d2r * rng.normal();
    std::vector<double> Mpost(nsamp), Mpre(nsamp);
    const double sdA = std::sqrt(C(0, 0)), gam = mm.skew[i];
    for (size_t s = 0; s < nsamp; ++s) {
      std::vector<double> x0(nm, 0.0);
      for (size_t a = 0; a < nm; ++a) {
        double v = 0.0;
        for (size_t k = 0; k <= a; ++k) v += Z[s * nm + k] * Lc(a, k);
        x0[a] = mm.ms(i, a) + v;
      }
      if (use_skew) {
        const double z = (x0[0] - mm.ms(i, 0)) / sdA;
        const double zz = 2.0 / gam * (std::pow(std::max(1.0 + gam * z / 6.0 - gam * gam / 36.0, 0.0), 3) - 1.0);
        x0[0] = mm.ms(i, 0) + sdA * zz;
      }
      double R1 = 0.0, R0 = 0.0;
      for (size_t a = 1; a < nm; ++a) {
        R1 += (sm.d(s, a) * x0[a] - ths[s] * sm.g(s, a)) * md.wgt[a - 1];
        R0 += x0[a] * md.wgt[a - 1];
      }
      const double A1 = sm.d(s, 0) * x0[0] - ths[s] * sm.g(s, 0) - sm.Jm[s];
      Mpost[s] = A1 - std::abs(R1);
      Mpre[s] = x0[0] - std::abs(R0);
    }
    std::vector<double> Mmin = Mpost, Mmx(nsamp);
    std::sort(Mmin.begin(), Mmin.end());
    for (size_t s = 0; s < nsamp; ++s) Mmx[s] = std::max(Mpost[s], Mpre[s]);
    std::sort(Mmx.begin(), Mmx.end());
    const double lam_s = p.at("storm_rate") * (1.0 + p.at("storm_seas") * c);
    for (size_t j = 0; j < barrier.size(); ++j) {
      double cnt = double(count_le(Mmin, -barrier[j]));
      if (downcross) cnt -= double(count_le(Mmx, -barrier[j]));
      out[j] += lam_s * cnt / double(nsamp);
    }
    if (samples)
      for (size_t s = 0; s < nsamp; s += std::max<size_t>(1, nsamp / 2000)) samples->push_back(Mmin[s]);
  }
  for (auto& x : out) x /= double(mm.co.size());
  return out;
}

// ---------------------------------------------------------------- clustering of down-crossings
double wh(double z, double gam) {
  if (std::abs(gam) < 1e-3) return z;
  gam = std::min(std::max(gam, -2.5), 2.5);
  return 2.0 / gam * (std::pow(std::max(1.0 + gam * z / 6.0 - gam * gam / 36.0, 0.0), 3) - 1.0);
}

namespace {
struct Draw {
  size_t n = 0, nm = 0;
  std::vector<double> Z;  // (n, nm)
  StormMap sm;
  std::vector<double> ths;
  double lam = 0.0;
};

std::vector<Draw> phase_draws(const Params& p, double b, const std::vector<double>& co, size_t nsamp, uint64_t seed,
                              std::vector<double>& wgt) {
  Pcg64 rng(seed);
  Modes md = modes(p);
  wgt = md.wgt;
  const double d2r = PI / 180.0;
  std::vector<Draw> out;
  for (double c : co) {
    Draw d;
    d.n = nsamp;
    d.nm = md.n.size() + 1;
    const double eb = background(p, b, c).eb;
    std::vector<double> Ep, tau;
    sample_storms(p, nsamp, rng, Ep, tau);
    d.sm = storm_map(p, b, Ep, tau, eb);
    d.ths.resize(nsamp);
    for (auto& t : d.ths) t = p.at("phi_seas") * d2r * c + p.at("phi_storm_sig") * d2r * rng.normal();
    d.Z.resize(nsamp * d.nm);
    for (auto& z : d.Z) z = rng.normal();
    d.lam = p.at("storm_rate") * (1.0 + p.at("storm_seas") * c);
    out.push_back(std::move(d));
  }
  return out;
}

struct CrossOut {
  std::vector<double> Mpre, Mpost;
  Mat x0, x1;
};
// pre- and post-storm end minima and states for a pre-storm law N(m, C) (+ skewness gam of A), first n draws
CrossOut cross(const Draw& dr, const std::vector<double>& wgt, const std::vector<double>& m, const Mat& C,
               const double* gam, size_t n, bool keep) {
  const size_t nm = m.size();
  if (n == 0 || n > dr.n) n = dr.n;
  Mat F = factor_sym(C);
  Mat FT = F.T();
  const double sdA = std::sqrt(0.5 * (C(0, 0) + C(0, 0)) + 1e-9);
  CrossOut o;
  o.Mpre.resize(n);
  o.Mpost.resize(n);
  if (keep) {
    o.x0 = Mat(n, nm);
    o.x1 = Mat(n, nm);
  }
  tbb::parallel_for(tbb::blocked_range<size_t>(0, n, 1024), [&](const tbb::blocked_range<size_t>& rg) {
    std::vector<double> x0(nm), x1(nm);
    for (size_t s = rg.begin(); s < rg.end(); ++s) {
      std::fill(x0.begin(), x0.end(), 0.0);
      const double* z = &dr.Z[s * nm];
      for (size_t k = 0; k < nm; ++k) {
        const double zk = z[k];
        const double* f = &FT.v[k * nm];
        for (size_t a = 0; a < nm; ++a) x0[a] += zk * f[a];
      }
      if (gam) x0[0] = sdA * wh(x0[0] / sdA, *gam);
      double R0 = 0.0, R1 = 0.0;
      for (size_t a = 0; a < nm; ++a) {
        x0[a] += m[a];
        x1[a] = dr.sm.d(s, a) * x0[a] - dr.ths[s] * dr.sm.g(s, a);
      }
      x1[0] -= dr.sm.Jm[s];
      for (size_t a = 1; a < nm; ++a) {
        R0 += x0[a] * wgt[a - 1];
        R1 += x1[a] * wgt[a - 1];
      }
      o.Mpre[s] = x0[0] - std::abs(R0);
      o.Mpost[s] = x1[0] - std::abs(R1);
      if (keep)
        for (size_t a = 0; a < nm; ++a) { o.x0(s, a) = x0[a]; o.x1(s, a) = x1[a]; }
    }
  });
  return o;
}

double down_rate(const CrossOut& c, double bj, size_t n = 0) {
  if (n == 0 || n > c.Mpre.size()) n = c.Mpre.size();
  size_t k = 0;
  for (size_t s = 0; s < n; ++s) k += (c.Mpost[s] < -bj) && (c.Mpre[s] >= -bj);
  return double(k) / double(n);
}

// conditional mean, second moment and third raw moment of A of the selected rows
void cond_moments(const Mat& x, const std::vector<char>& mask, std::vector<double>& m, Mat& P, double& T) {
  const size_t nm = x.c;
  m.assign(nm, 0.0);
  P = Mat(nm, nm);
  T = 0.0;
  size_t k = 0;
  for (size_t s = 0; s < x.r; ++s) {
    if (!mask[s]) continue;
    ++k;
    const double* r = &x.v[s * nm];
    for (size_t a = 0; a < nm; ++a) {
      m[a] += r[a];
      for (size_t b2 = 0; b2 < nm; ++b2) P(a, b2) += r[a] * r[b2];
    }
    T += r[0] * r[0] * r[0];
  }
  for (auto& v : m) v /= double(k);
  for (auto& v : P.v) v /= double(k);
  T /= double(k);
}
}  // namespace

ClumpResult clump_excess(const Params& p, double b, const std::vector<double>& barriers, const ModalMoments& mm,
                         bool use_skew, double years_fwd, size_t nsamp, size_t nfw, uint64_t seed, int stride,
                         int min_cond, int sub) {
  const int nph = (int)mm.co.size();
  const int nfwd = int(std::round(years_fwd * nph)) * sub;
  const double dt_h = HOURS_PER_YEAR / nph / sub, dt_y = 1.0 / nph / sub;
  std::vector<double> wgt;
  auto draws = phase_draws(p, b, mm.co, nsamp, seed, wgt);
  const size_t nb = barriers.size(), nm = mm.ms.c;
  auto msv = [&](int i) { return std::vector<double>(&mm.ms.v[i * nm], &mm.ms.v[(i + 1) * nm]); };
  Nd<double> L0({(size_t)nph, nb}), L0s({(size_t)nph, nb});
  for (int k = 0; k < nph; ++k) {
    CrossOut c = cross(draws[k], wgt, msv(k), mm.Cs[k], use_skew ? &mm.skew[k] : nullptr, 0, false);
    for (size_t j = 0; j < nb; ++j) {
      L0(k, j) = draws[k].lam * down_rate(c, barriers[j]);
      L0s(k, j) = draws[k].lam * down_rate(c, barriers[j], nfw);
    }
  }
  std::vector<double> num(nb, 0.0), den(nb, 0.0);
  for (int i = 0; i < nph; i += stride) {
    CrossOut c = cross(draws[i], wgt, msv(i), mm.Cs[i], use_skew ? &mm.skew[i] : nullptr, 0, true);
    std::vector<double> nus(nb, NaN);
    tbb::parallel_for(size_t(0), nb, [&](size_t j) {
      const double bj = barriers[j];
      std::vector<char> mask(c.Mpre.size());
      int cnt = 0;
      for (size_t s = 0; s < mask.size(); ++s) cnt += mask[s] = (c.Mpost[s] < -bj) && (c.Mpre[s] >= -bj);
      if (cnt < min_cond) return;
      std::vector<double> m_;
      Mat P_;
      double T_;
      cond_moments(c.x1, mask, m_, P_, T_);
      double nu = -0.5 * L0s(i, j) * dt_y;
      for (int k = 1; k <= nfwd; ++k) {
        const int ph_prev = (i + (k - 1) / sub) % nph, phk = (i + k / sub) % nph;
        advance_phase(mm.coef[ph_prev], m_, P_, T_, dt_h, std::max(40 / sub, 8));
        Mat C_ = P_ - outer(m_, m_);
        double g;
        const double* gp = nullptr;
        if (use_skew) {
          const double vA = std::max(C_(0, 0), 1e-12);
          g = (T_ - 3.0 * m_[0] * vA - m_[0] * m_[0] * m_[0]) / std::pow(vA, 1.5);
          gp = &g;
        }
        CrossOut a = cross(draws[phk], wgt, m_, C_, gp, nfw, false);
        const double rc = draws[phk].lam * down_rate(a, bj);
        nu += (k == nfwd ? 0.5 : 1.0) * (rc - L0s(phk, j)) * dt_y;
      }
      nus[j] = nu;
    });
    for (size_t j = 0; j < nb; ++j)
      if (!std::isnan(nus[j])) {
        num[j] += L0(i, j) * nus[j];
        den[j] += L0(i, j);
      }
  }
  ClumpResult r;
  for (size_t j = 0; j < nb; ++j) {
    r.nu.push_back(den[j] > 0 ? num[j] / std::max(den[j], 1e-300) : NaN);
    double s = 0.0;
    for (int k = 0; k < nph; ++k) s += L0(k, j);
    r.L0.push_back(s / nph);
  }
  return r;
}

std::function<double(double)> clump_fn(const std::vector<double>& barriers, const std::vector<double>& nu) {
  std::vector<double> bb, nn;
  for (size_t i = 0; i < nu.size(); ++i)
    if (std::isfinite(nu[i])) {
      bb.push_back(barriers[i]);
      nn.push_back(std::max(nu[i], 0.0));
    }
  return [bb, nn](double x) { return bb.empty() ? NaN : np_interp(x, bb, nn); };
}

// ---------------------------------------------------------------- first crossings: state-resolved pair counting
namespace {
struct Fine {
  Mat mf;               // (nph*sub, nm)
  std::vector<Mat> Cf;  // nph*sub
  std::vector<double> sf;
  Mat ef;
};
Fine fine_moments(const ModalMoments& mm, int sub) {
  const int nph = (int)mm.ms.r;
  const size_t nm = mm.ms.c;
  const double dt_h = HOURS_PER_YEAR / nph / sub;
  Fine o;
  o.mf = Mat(nph * sub, nm);
  o.Cf.assign(nph * sub, Mat(nm, nm));
  o.sf.assign(nph * sub, 0.0);
  o.ef = Mat(nph * sub, nm);
  for (int i = 0; i < nph; ++i) {
    const int j = (i - 1 + nph) % nph;
    std::vector<double> m(&mm.ms.v[j * nm], &mm.ms.v[(j + 1) * nm]);
    Mat P = mm.Cs[j] + outer(m, m);
    const double vA = mm.Cs[j](0, 0);
    double T3 = mm.skew[j] * std::pow(vA, 1.5) + 3.0 * m[0] * vA + m[0] * m[0] * m[0];
    const Coef& cf = mm.coef[i];
    for (int q = 0; q < sub; ++q) {
      advance_phase(cf, m, P, T3, dt_h, std::max(40 / sub, 8));
      const int g = i * sub + q;
      Mat C = P - outer(m, m);
      for (size_t k = 0; k < nm; ++k) {
        o.mf(g, k) = m[k];
        o.ef(g, k) = std::exp(-(cf.mu[k] + cf.lam_s * (1.0 - cf.md[k])) * dt_h);
      }
      o.Cf[g] = C;
      o.sf[g] = (T3 - 3.0 * m[0] * C(0, 0) - m[0] * m[0] * m[0]) / std::pow(C(0, 0), 1.5);
    }
  }
  return o;
}
}  // namespace

FreshExcess fresh_excess(const Params& p, double b, const std::vector<double>& barriers, const ModalMoments& mm,
                         double years_back, size_t nsamp, size_t nfw, uint64_t seed, int stride, int min_cond, int sub,
                         int nbin, int per_bin) {
  const int nph = (int)mm.ms.r;
  const size_t nm = mm.ms.c, nb = barriers.size();
  const int nback = int(std::round(years_back * nph)) * sub;
  const double dt_y = 1.0 / nph / sub;
  const int ng = nph * sub;
  std::vector<double> wgt;
  auto draws = phase_draws(p, b, mm.co, nsamp, seed, wgt);
  Fine fm = fine_moments(mm, sub);
  auto row = [&](const Mat& A, int i) { return std::vector<double>(&A.v[i * A.c], &A.v[(i + 1) * A.c]); };
  Nd<double> L0({(size_t)nph, nb}), L0f({(size_t)ng, nb});
  for (int k = 0; k < nph; ++k) {
    CrossOut c = cross(draws[k], wgt, row(mm.ms, k), mm.Cs[k], &mm.skew[k], 0, false);
    for (size_t j = 0; j < nb; ++j) L0(k, j) = draws[k].lam * down_rate(c, barriers[j]);
  }
  for (int g = 0; g < ng; ++g) {
    CrossOut c = cross(draws[g / sub], wgt, row(fm.mf, g), fm.Cf[g], &fm.sf[g], nfw, false);
    for (size_t j = 0; j < nb; ++j) L0f(g, j) = draws[g / sub].lam * down_rate(c, barriers[j]);
  }
  std::vector<double> num(nb, 0.0), numn(nb, 0.0), den(nb, 0.0);
  for (int i = 0; i < nph; i += stride) {
    const int g0 = i * sub + sub - 1;
    Mat Cj(nm, nm);
    for (size_t a = 0; a < nm; ++a)
      for (size_t c2 = 0; c2 < nm; ++c2) Cj(a, c2) = 0.5 * (mm.Cs[i](a, c2) + mm.Cs[i](c2, a)) + (a == c2 ? 1e-9 : 0.0);
    CrossOut c = cross(draws[i], wgt, row(mm.ms, i), mm.Cs[i], &mm.skew[i], 0, true);
    Mat Cinv = inv(Cj);
    std::vector<Mat> gains;
    std::vector<double> phi(nm, 1.0);
    for (int k = 1; k <= nback; ++k) {
      const int ge = ((g0 - k + 1) % ng + ng) % ng, gc = ((g0 - k) % ng + ng) % ng;
      for (size_t a = 0; a < nm; ++a) phi[a] *= fm.ef(ge, a);
      Mat Bk = fm.Cf[gc];
      for (size_t a = 0; a < nm; ++a)
        for (size_t c2 = 0; c2 < nm; ++c2) Bk(a, c2) *= phi[c2];
      gains.push_back(matmul(Bk, Cinv));
    }
    std::vector<double> kaps(nb, NaN), nms(nb, NaN);
    tbb::parallel_for(size_t(0), nb, [&](size_t j) {
      const double bj = barriers[j];
      std::vector<size_t> sel;
      for (size_t s = 0; s < c.Mpre.size(); ++s)
        if ((c.Mpost[s] < -bj) && (c.Mpre[s] >= -bj)) sel.push_back(s);
      const int nc = (int)sel.size();
      if (nc < min_cond) return;
      std::vector<double> mp(nc);
      for (int s = 0; s < nc; ++s) mp[s] = c.Mpre[sel[s]];
      const int nbq = std::max(1, std::min(nbin, nc / per_bin));
      std::vector<double> srt = mp, edges;
      std::sort(srt.begin(), srt.end());
      for (double q : linspace(0.0, 1.0, nbq + 1)) edges.push_back(quantile_sorted(srt, q));
      std::vector<int> which(nc);
      for (int s = 0; s < nc; ++s) {
        const int w = int(std::upper_bound(edges.begin(), edges.end(), mp[s]) - edges.begin()) - 1;
        which[s] = std::min(std::max(w, 0), nbq - 1);
      }
      double kap = 0.0, nmean = 0.0;
      for (int q = 0; q < nbq; ++q) {
        std::vector<size_t> rows;
        for (int s = 0; s < nc; ++s)
          if (which[s] == q) rows.push_back(sel[s]);
        const size_t nq = rows.size();
        const double share = double(nq) / nc;
        std::vector<double> dm(nm, 0.0);
        for (size_t r : rows)
          for (size_t a = 0; a < nm; ++a) dm[a] += c.x0(r, a);
        for (size_t a = 0; a < nm; ++a) dm[a] = dm[a] / double(nq) - mm.ms(i, a);
        Mat Sq(nm, nm);
        if (nq > 2) {
          std::vector<double> mq(nm, 0.0);
          for (size_t r : rows)
            for (size_t a = 0; a < nm; ++a) mq[a] += c.x0(r, a);
          for (auto& v : mq) v /= double(nq);
          for (size_t r : rows)
            for (size_t a = 0; a < nm; ++a)
              for (size_t c2 = 0; c2 < nm; ++c2) Sq(a, c2) += (c.x0(r, a) - mq[a]) * (c.x0(r, c2) - mq[c2]);
          for (auto& v : Sq.v) v /= double(nq - 1);
        }
        Mat CS = Cj - Sq;
        double n = 0.0;
        for (int k = 1; k <= nback; ++k) {
          const int g = ((g0 - k) % ng + ng) % ng;
          const Mat& B = gains[k - 1];
          Mat Cc = fm.Cf[g] - matmul(matmul(B, CS), B.T());
          std::vector<double> mean = row(fm.mf, g), Bd = matvec(B, dm);
          for (size_t a = 0; a < nm; ++a) mean[a] += Bd[a];
          CrossOut a = cross(draws[g / sub], wgt, mean, Cc, &fm.sf[g], nfw, false);
          const double rc = draws[g / sub].lam * down_rate(a, bj);
          n += (k == nback ? 0.5 : 1.0) * (rc - L0f(g, j)) * dt_y;
        }
        kap += share / (1.0 + std::max(n, 0.0));
        nmean += share * n;
      }
      kaps[j] = kap;
      nms[j] = nmean;
    });
    for (size_t j = 0; j < nb; ++j)
      if (!std::isnan(kaps[j])) {
        num[j] += L0(i, j) * kaps[j];
        numn[j] += L0(i, j) * nms[j];
        den[j] += L0(i, j);
      }
  }
  FreshExcess r;
  for (size_t j = 0; j < nb; ++j) {
    const bool ok = den[j] > 0;
    r.kappa.push_back(ok ? num[j] / std::max(den[j], 1e-300) : NaN);
    r.nbar.push_back(ok ? numn[j] / std::max(den[j], 1e-300) : NaN);
    r.inv1pn.push_back(1.0 / (1.0 + std::max(r.nbar.back(), 0.0)));
    if (!ok) r.inv1pn.back() = NaN;
    double s = 0.0;
    for (int k = 0; k < nph; ++k) s += L0(k, j);
    r.L0.push_back(s / nph);
  }
  return r;
}

// ---------------------------------------------------------------- first crossings: fresh-state (mixture) closure
FreshState fresh_state_rate(const Params& p, double b, const std::vector<double>& barriers, const ModalMoments& mm,
                            double years_fwd, size_t nsamp, uint64_t seed, int sub, int min_cond, int nit, double damp,
                            double tol, bool verbose) {
  const int nph = (int)mm.ms.r;
  const size_t nm = mm.ms.c, nb = barriers.size();
  const int nfwd = int(std::round(years_fwd * nph)) * sub;
  const double dt_h = HOURS_PER_YEAR / nph / sub, dt_y = 1.0 / nph / sub;
  std::vector<double> wgt;
  auto draws = phase_draws(p, b, mm.co, nsamp, seed, wgt);
  auto row = [&](const Mat& A, int i) { return std::vector<double>(&A.v[i * A.c], &A.v[(i + 1) * A.c]); };
  auto third = [](const std::vector<double>& m, const Mat& C, double gam) {
    return gam * std::pow(C(0, 0), 1.5) + 3.0 * m[0] * C(0, 0) + m[0] * m[0] * m[0];
  };
  auto valid = [](const Mat& C, double tolv = 1e-9) {
    if (!(C(0, 0) > 1e-8)) return false;
    Mat S = (C + C.T()) * 0.5;
    std::vector<double> w;
    Mat V;
    eigh(S, w, V);
    return w[0] > -tolv;
  };
  std::vector<Mat> Ps(nph);
  std::vector<double> Ts(nph);
  for (int i = 0; i < nph; ++i) {
    auto m = row(mm.ms, i);
    Ps[i] = mm.Cs[i] + outer(m, m);
    Ts[i] = third(m, mm.Cs[i], mm.skew[i]);
  }
  // unconditional path on the fine grid from every phase end
  std::vector<std::vector<std::vector<double>>> bm(nph);
  std::vector<std::vector<Mat>> bP(nph);
  std::vector<std::vector<double>> bT(nph);
  for (int i = 0; i < nph; ++i) {
    auto m_ = row(mm.ms, i);
    Mat P_ = Ps[i];
    double T_ = Ts[i];
    bm[i].push_back(m_); bP[i].push_back(P_); bT[i].push_back(T_);
    for (int k = 1; k <= nfwd; ++k) {
      advance_phase(mm.coef[(i + 1 + (k - 1) / sub) % nph], m_, P_, T_, dt_h, std::max(40 / sub, 8));
      bm[i].push_back(m_); bP[i].push_back(P_); bT[i].push_back(T_);
    }
  }
  std::vector<int> tgt(nfwd + 1);
  std::vector<double> wk(nfwd + 1, dt_y);
  for (int k = 0; k <= nfwd; ++k) tgt[k] = (k + sub / 2) / sub;
  wk[0] = wk[nfwd] = 0.5 * dt_y;
  FreshState out;
  for (size_t j = 0; j < nb; ++j) {
    const double bj = barriers[j];
    std::vector<double> hit0(nph);
    for (int i = 0; i < nph; ++i) {
      CrossOut c = cross(draws[i], wgt, row(mm.ms, i), mm.Cs[i], &mm.skew[i], 0, false);
      hit0[i] = draws[i].lam * down_rate(c, bj);
    }
    std::vector<double> f = hit0;
    Mat m0 = mm.ms;
    std::vector<Mat> C0 = mm.Cs;
    std::vector<double> g0 = mm.skew;
    double err = NaN;
    int nshrink = 0;
    for (int it = 0; it < nit; ++it) {
      Mat Sm(nph, nm);
      std::vector<Mat> SP(nph, Mat(nm, nm));
      std::vector<double> ST(nph, 0.0), fn(nph);
      std::vector<std::vector<double>> dms(nph);
      // per starting phase: deviation paths (independent), accumulated afterwards in phase order
      std::vector<std::vector<std::tuple<int, std::vector<double>, Mat, double>>> contrib(nph);
      tbb::parallel_for(0, nph, [&](int i) {
        CrossOut c = cross(draws[i], wgt, row(m0, i), C0[i], &g0[i], 0, true);
        std::vector<char> mask(c.Mpre.size());
        int cnt = 0;
        for (size_t s = 0; s < mask.size(); ++s) cnt += mask[s] = (c.Mpost[s] < -bj) && (c.Mpre[s] >= -bj);
        fn[i] = draws[i].lam * double(cnt) / double(mask.size());
        if (cnt < min_cond) return;
        std::vector<double> m_;
        Mat P_;
        double T_;
        cond_moments(c.x1, mask, m_, P_, T_);
        for (int k = 0; k <= nfwd; ++k) {
          if (k > 0) advance_phase(mm.coef[(i + 1 + (k - 1) / sub) % nph], m_, P_, T_, dt_h, std::max(40 / sub, 8));
          std::vector<double> dm(nm);
          for (size_t a = 0; a < nm; ++a) dm[a] = m_[a] - bm[i][k][a];
          contrib[i].emplace_back((i + tgt[k]) % nph, dm, P_ - bP[i][k], T_ - bT[i][k]);
        }
      });
      for (int i = 0; i < nph; ++i)
        for (int k = 0; k < (int)contrib[i].size(); ++k) {
          auto& [g, dm, dP, dT] = contrib[i][k];
          for (size_t a = 0; a < nm; ++a) Sm(g, a) += wk[k] * f[i] * dm[a];
          for (size_t q = 0; q < dP.v.size(); ++q) SP[g].v[q] += wk[k] * f[i] * dP.v[q];
          ST[g] += wk[k] * f[i] * dT;
        }
      bool ok = true;
      Mat m1(nph, nm);
      std::vector<Mat> C1(nph);
      std::vector<double> g1(nph);
      for (int i = 0; i < nph && ok; ++i) {
        std::vector<double> mi(nm);
        for (size_t a = 0; a < nm; ++a) mi[a] = m1(i, a) = mm.ms(i, a) - Sm(i, a);
        Mat P1 = Ps[i] - SP[i];
        C1[i] = P1 - outer(mi, mi);
        if (!valid(C1[i])) { ok = false; break; }
        const double vA = C1[i](0, 0);
        g1[i] = ((Ts[i] - ST[i]) - 3.0 * mi[0] * vA - mi[0] * mi[0] * mi[0]) / std::pow(vA, 1.5);
      }
      if (!ok) {
        for (auto& x : f) x *= 0.7;
        ++nshrink;
        continue;
      }
      m0 = m1;
      C0 = C1;
      g0 = g1;
      double e = 0.0;
      for (int i = 0; i < nph; ++i) e = std::max(e, std::abs(fn[i] - f[i]));
      err = e / std::max(*std::max_element(f.begin(), f.end()), 1e-300);
      for (int i = 0; i < nph; ++i) f[i] = (1.0 - damp) * f[i] + damp * fn[i];
      if (verbose) std::printf("  b %.0f it %d f %.5f err %.2e\n", bj, it, np_mean(f), err);
      if (it > 0 && err < tol) break;
    }
    out.f.push_back(np_mean(f));
    out.one_step.push_back(np_mean(hit0));
    std::vector<double> mA(nph), vA(nph);
    for (int i = 0; i < nph; ++i) { mA[i] = m0(i, 0); vA[i] = C0[i](0, 0); }
    out.mean_A.push_back(np_mean(mA));
    out.sd_A.push_back(std::sqrt(np_mean(vA)));
    out.err.push_back(err);
    out.nshrink.push_back(nshrink);
  }
  return out;
}

}  // namespace coast::code::an

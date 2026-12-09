// C++ port of code/analytic_shelter.py (see include/coast/code/analytic_shelter.hpp).
#include "coast/code/analytic_shelter.hpp"

#include <tbb/parallel_for.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "coast/stats.hpp"

namespace coast::code::ash {

namespace {
const double NaN = std::numeric_limits<double>::quiet_NaN();

// lower factor F with F F^T = 0.5 (C + C^T) + 1e-9 I; returns it transposed (row k = column k of F)
std::vector<double> factor_T(const Mat& C, double& c00) {
  const size_t n = C.r;
  Mat Cj(n, n);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) Cj(i, j) = 0.5 * (C(i, j) + C(j, i)) + (i == j ? 1e-9 : 0.0);
  c00 = Cj(0, 0);
  Mat F = sqrt_factor(Cj);
  return F.T().v;
}

// independent stream per (seed, phase)
uint64_t phase_seed(uint64_t seed, int phase) { return seed * 1000003ULL + uint64_t(phase) + 1ULL; }
}  // namespace

double kd_np(double delta, bool smooth) { return kd_of_delta(delta, smooth); }

Sheltered::Sheltered(const Params& p_, double b_, int mode_, double ell_, double eps2_, int nm_)
    : p(p_), b(b_), ell(ell_), eps2(eps2_), mode(mode_) {
  if (!(mode == 0 || mode == 1 || mode == 3))
    throw std::runtime_error("the lee-only variant (mode 2) is not differentiable in the wave angle");
  N = int(p.at("N"));
  L = p.at("L");
  dy = L / N;
  ray_angles(N, L, ell, psi0, psiL);
  K0.resize(N);
  K(1.0, 0.0, K0.data());
  Mat A(N, N);
  for (int j = 0; j + 1 < N; ++j) {  // face between cells j and j+1
    const double c = std::pow(0.5 * (K0[j] + K0[j + 1]), 2.5);
    A(j, j) += c;
    A(j + 1, j + 1) += c;
    A(j, j + 1) -= c;
    A(j + 1, j) -= c;
  }
  for (auto& x : A.v) x /= dy * dy;
  std::vector<double> w;
  Mat Vf;
  eigh(A, w, Vf);
  w[0] = 0.0;
  double s0 = 0.0;
  for (int i = 0; i < N; ++i) s0 += Vf(i, 0);
  if (s0 < 0)
    for (int i = 0; i < N; ++i) Vf(i, 0) *= -1.0;
  nm = nm_ < 0 ? N : nm_;
  lam.assign(w.begin(), w.begin() + nm);
  V = Mat(N, nm);
  for (int i = 0; i < N; ++i)
    for (int k = 0; k < nm; ++k) V(i, k) = Vf(i, k);
  VT_.resize(size_t(nm) * N);
  for (int k = 0; k < nm; ++k)
    for (int i = 0; i < N; ++i) VT_[size_t(k) * N + i] = V(i, k);
}

void Sheltered::K(double E, double phi, double* out) const {
  if (mode == 0) {
    for (int i = 0; i < N; ++i) out[i] = 1.0;
    return;
  }
  const double hb = 4.0 * std::sqrt(E) / GAMMA_B;
  double th = std::sqrt(std::max(ell * p.at("tan_beta") / hb, 1.0)) * phi;
  th = std::min(std::max(th, -60.0 * D2R), 60.0 * D2R) / D2R;
  const bool sm = mode == 3;
  for (int i = 0; i < N; ++i) out[i] = kd_np(th - psi0[i], sm) * kd_np(-th - psiL[i], sm);
}

void Sheltered::force(double E, double phi, double* out) const {
  std::vector<double> Kv(N), Q(N + 1, 0.0);
  K(E, phi, Kv.data());
  const double kappa = p.at("kappa"), Dc = p.at("Dc"), ce = p.at("c_ero"), ca = p.at("c_acc");
  const double sqE = std::sqrt(E), E54 = std::pow(E, 1.25);
  for (int j = 0; j + 1 < N; ++j) {
    const double kf = 0.5 * (Kv[j] + Kv[j + 1]);
    const double dH = 4.0 * sqE * (Kv[j + 1] - Kv[j]) / dy;
    const double ang = phi * std::pow(kf, 0.38);
    Q[j + 1] = kappa * E54 * std::pow(kf, 2.5) * (std::sin(2.0 * ang) - eps2 * std::cos(ang) * dH);
  }
  for (int i = 0; i < N; ++i) {
    const double El = Kv[i] * Kv[i] * E;
    const double dE = El - b;
    const double c = dE > 0.0 ? ce : ca;
    out[i] = -(Q[i + 1] - Q[i]) / (Dc * dy) + c * std::sqrt(El) * dE;
  }
}

void Sheltered::relax(double E, double* out) const {
  const double a = std::abs(p.at("a")), ce = std::abs(p.at("c_ero")), ca = std::abs(p.at("c_acc"));
  for (int i = 0; i < N; ++i) {
    const double El = K0[i] * K0[i] * E;
    out[i] = a * (El > b ? ce : ca) * std::sqrt(El);
  }
}

// ---------------------------------------------------------------- storms
StormTable Sheltered::storm_table(double eb, double thb, int nhp, int ntau, int nth, int nz, double th_max) const {
  StormTable t;
  t.hp = linspace(p.at("storm_hs0"), p.at("storm_hs_max"), nhp);
  t.tau = linspace(0.5 * p.at("storm_dur_min"), 0.5 * p.at("storm_dur_max"), ntau);
  t.thg = linspace(-th_max, th_max, nth);
  for (auto& x : t.thg) x *= D2R;
  const std::vector<double> z = linspace(-4.0, 4.0, nz);
  std::vector<double> Es(size_t(nhp) * nz), E(size_t(nhp) * nz);
  for (int ih = 0; ih < nhp; ++ih)
    for (int iz = 0; iz < nz; ++iz) {
      Es[ih * nz + iz] = (t.hp[ih] * t.hp[ih] / 16.0) * std::exp(-0.5 * z[iz] * z[iz]);
      E[ih * nz + iz] = eb + Es[ih * nz + iz];
    }
  std::vector<double> fb(N), rb(N), r(N);
  force(eb, thb, fb.data());
  relax(eb, rb.data());
  const double Db = D(eb);
  // rho (nhp, nz, nm): decay rate of every mode during the storm
  Nd<double> rho({(size_t)nhp, (size_t)nz, (size_t)nm});
  for (int ih = 0; ih < nhp; ++ih)
    for (int iz = 0; iz < nz; ++iz) {
      const double e = E[ih * nz + iz];
      relax(e, r.data());
      const double dD = D(e) - Db;
      for (int k = 0; k < nm; ++k) {
        double s = 0.0;
        for (int i = 0; i < N; ++i) s += (r[i] - rb[i]) * V(i, k) * V(i, k);
        rho(ih, iz, k) = dD * lam[k] + s;
      }
    }
  const double dz = z[1] - z[0];
  Nd<double> cum({(size_t)nhp, (size_t)nz, (size_t)nm}, 0.0);
  for (int ih = 0; ih < nhp; ++ih)
    for (int k = 0; k < nm; ++k)
      for (int iz = nz - 2; iz >= 0; --iz)
        cum(ih, iz, k) = 0.5 * (rho(ih, iz + 1, k) + rho(ih, iz, k)) * dz + cum(ih, iz + 1, k);
  // W (ntau, nhp, nz, nm)
  std::vector<double> W(size_t(ntau) * nhp * nz * nm);
  auto Wi = [&](int it, int ih, int iz, int k) -> double& { return W[((size_t(it) * nhp + ih) * nz + iz) * nm + k]; };
  for (int it = 0; it < ntau; ++it)
    for (int ih = 0; ih < nhp; ++ih)
      for (int iz = 0; iz < nz; ++iz)
        for (int k = 0; k < nm; ++k) Wi(it, ih, iz, k) = std::exp(-t.tau[it] * cum(ih, iz, k));
  t.d = Nd<double>({(size_t)nhp, (size_t)ntau, (size_t)nm});
  for (int ih = 0; ih < nhp; ++ih)
    for (int it = 0; it < ntau; ++it)
      for (int k = 0; k < nm; ++k) t.d(ih, it, k) = Wi(it, ih, 0, k);
  t.u = Nd<double>({(size_t)nhp, (size_t)ntau, (size_t)nth, (size_t)nm});
  std::vector<double> f(N), g(size_t(nhp) * nz * nm), y(nz);
  for (int j = 0; j < nth; ++j) {
    const double th = t.thg[j];
    for (int ih = 0; ih < nhp; ++ih)
      for (int iz = 0; iz < nz; ++iz) {
        const size_t q = size_t(ih) * nz + iz;
        force(E[q], (Es[q] * th + eb * thb) / E[q], f.data());
        for (int i = 0; i < N; ++i) f[i] -= fb[i];
        for (int k = 0; k < nm; ++k) {
          double s = 0.0;
          const double* vk = &VT_[size_t(k) * N];
          for (int i = 0; i < N; ++i) s += f[i] * vk[i];
          g[q * nm + k] = s;
        }
      }
    for (int ih = 0; ih < nhp; ++ih)
      for (int it = 0; it < ntau; ++it)
        for (int k = 0; k < nm; ++k) {
          std::vector<double> seg(nz - 1);
          for (int iz = 0; iz + 1 < nz; ++iz) {
            const double y0 = Wi(it, ih, iz, k) * g[(size_t(ih) * nz + iz) * nm + k];
            const double y1 = Wi(it, ih, iz + 1, k) * g[(size_t(ih) * nz + iz + 1) * nm + k];
            seg[iz] = (z[iz + 1] - z[iz]) * (y1 + y0) / 2.0;
          }
          t.u.v[((size_t(ih) * ntau + it) * nth + j) * nm + k] = t.tau[it] * np_sum(seg);
        }
  }
  return t;
}

void Sheltered::interp(const StormTable& tab, double hp_s, double tau_s, double th_s, double* d, double* u) {
  const size_t nhp = tab.hp.size(), ntau = tab.tau.size(), nth = tab.thg.size(), nm = tab.d.dim(2);
  auto clip = [](double x, double hi) { return std::min(std::max(x, 0.0), hi); };
  const double fi = clip((hp_s - tab.hp[0]) / (tab.hp[1] - tab.hp[0]), nhp - 1 - 1e-9);
  const double fk = clip((tau_s - tab.tau[0]) / (tab.tau[1] - tab.tau[0]), ntau - 1 - 1e-9);
  const double fj = clip((th_s - tab.thg[0]) / (tab.thg[1] - tab.thg[0]), nth - 1 - 1e-9);
  const size_t i = size_t(fi), k = size_t(fk), j = size_t(fj);
  const double a = fi - i, c = fk - k, e = fj - j;
  const double w00 = (1 - a) * (1 - c), w10 = a * (1 - c), w01 = (1 - a) * c, w11 = a * c;
  const double* d00 = &tab.d.v[(i * ntau + k) * nm];
  const double* d10 = &tab.d.v[((i + 1) * ntau + k) * nm];
  const double* d01 = &tab.d.v[(i * ntau + k + 1) * nm];
  const double* d11 = &tab.d.v[((i + 1) * ntau + k + 1) * nm];
  for (size_t q = 0; q < nm; ++q) d[q] = w00 * d00[q] + w10 * d10[q] + w01 * d01[q] + w11 * d11[q];
  auto U = [&](size_t ii, size_t kk, size_t jj) { return &tab.u.v[((ii * ntau + kk) * nth + jj) * nm]; };
  const double* a0 = U(i, k, j); const double* a1 = U(i + 1, k, j);
  const double* a2 = U(i, k + 1, j); const double* a3 = U(i + 1, k + 1, j);
  const double* b0 = U(i, k, j + 1); const double* b1 = U(i + 1, k, j + 1);
  const double* b2 = U(i, k + 1, j + 1); const double* b3 = U(i + 1, k + 1, j + 1);
  for (size_t q = 0; q < nm; ++q)
    u[q] = 0.0 + (1 - e) * (w00 * a0[q] + w10 * a1[q] + w01 * a2[q] + w11 * a3[q]) +
           e * (w00 * b0[q] + w10 * b1[q] + w01 * b2[q] + w11 * b3[q]);
}

void Sheltered::sample_storms(size_t n, Pcg64& rng, std::vector<double>& hp, std::vector<double>& tau) const {
  hp.resize(n);
  tau.resize(n);
  const double hs0 = p.at("storm_hs0"), sc = p.at("storm_hs_scale"), hmax = p.at("storm_hs_max");
  const double dmin = p.at("storm_dur_min"), dmax = p.at("storm_dur_max");
  for (size_t i = 0; i < n; ++i) hp[i] = std::min(hs0 + sc * rng.exponential(), hmax);
  for (size_t i = 0; i < n; ++i) tau[i] = 0.5 * (dmin + (dmax - dmin) * rng.random());
}

// ---------------------------------------------------------------- moment equations
void Sheltered::coefs(int nphase, size_t nsamp, uint64_t seed) {
  Pcg64 rng(seed);
  std::vector<double> xq, wq;
  an::gh(xq, wq);
  const size_t nq = xq.size();
  co.clear();
  for (int i = 0; i < nphase; ++i) co.push_back(std::cos((i + 0.5) / nphase * 2.0 * PI));
  const double nu_th = 1.0 / p.at("phi_tau"), nu_E = 1.0 / p.at("hs_tau");
  const double sig_b = p.at("phi_sig") * D2R, sig_s = p.at("phi_storm_sig") * D2R;
  // random numbers in the order of the Python code (one stream over the phases)
  std::vector<std::vector<double>> HP(nphase), TAU(nphase), TH(nphase);
  for (int ip = 0; ip < nphase; ++ip) {
    const double thb = p.at("phi_seas") * D2R * co[ip];
    sample_storms(nsamp, rng, HP[ip], TAU[ip]);
    TH[ip].resize(nsamp);
    for (auto& x : TH[ip]) x = thb + sig_s * rng.normal();
  }
  coef.assign(nphase, Coef());
  tabs.assign(nphase, Tab());
  tbb::parallel_for(0, nphase, [&](int ip) {
    const double c = co[ip];
    const double mu_l = 2.0 * (std::log(p.at("hs_med")) + p.at("hs_seas") * c) - std::log(16.0);
    const double s_l = 2.0 * p.at("hs_sig");
    std::vector<double> Eq(nq);
    for (size_t i = 0; i < nq; ++i) Eq[i] = std::exp(mu_l + s_l * xq[i]);
    const double eb = std::exp(mu_l + 0.5 * s_l * s_l);
    const double thb = p.at("phi_seas") * D2R * c;
    // angle-averaged forcing H and equivalent linear gain f1m (energy nodes x modes)
    Mat H(nq, nm), f1m(nq, nm);
    std::vector<double> fq(N), ha(N), fa(N);
    for (size_t i = 0; i < nq; ++i) {
      std::fill(ha.begin(), ha.end(), 0.0);
      std::fill(fa.begin(), fa.end(), 0.0);
      for (size_t k = 0; k < nq; ++k) {
        force(Eq[i], thb + sig_b * xq[k], fq.data());
        for (int n = 0; n < N; ++n) {
          ha[n] += wq[k] * fq[n];
          fa[n] += wq[k] * xq[k] * fq[n];
        }
      }
      for (int k = 0; k < nm; ++k) {
        double s1 = 0.0, s2 = 0.0;
        for (int n = 0; n < N; ++n) { s1 += ha[n] * V(n, k); s2 += fa[n] * V(n, k); }
        H(i, k) = s1;
        f1m(i, k) = s2 / sig_b;
      }
    }
    Coef cf;
    cf.F.assign(nm, 0.0);
    for (size_t i = 0; i < nq; ++i)
      for (int k = 0; k < nm; ++k) cf.F[k] += wq[i] * H(i, k);
    std::vector<double> rr(N, 0.0), rel(N);
    double wD = 0.0;
    for (size_t i = 0; i < nq; ++i) {
      relax(Eq[i], rel.data());
      for (int n = 0; n < N; ++n) rr[n] += wq[i] * rel[n];
      wD += wq[i] * D(Eq[i]);
    }
    Mat Rb(nm, nm);
    for (int a = 0; a < nm; ++a)
      for (int b2 = 0; b2 < nm; ++b2) {
        double s = 0.0;
        for (int n = 0; n < N; ++n) s += V(n, a) * rr[n] * V(n, b2);
        Rb(a, b2) = s;
      }
    cf.mu.resize(nm);
    cf.Goff = Rb;
    for (int k = 0; k < nm; ++k) {
      cf.mu[k] = lam[k] * wD + Rb(k, k);
      cf.Goff(k, k) = 0.0;
    }
    cf.Q = Mat(nm, nm);
    for (int a = 0; a < nm; ++a)
      for (int b2 = 0; b2 < nm; ++b2) {
        double cth = 0.0, ce = 0.0;
        for (size_t i = 0; i < nq; ++i) {
          cth += f1m(i, a) * wq[i] * f1m(i, b2);
          ce += (H(i, a) - cf.F[a]) * wq[i] * (H(i, b2) - cf.F[b2]);
        }
        cth *= sig_b * sig_b;
        cf.Q(a, b2) = cth * (1.0 / (cf.mu[a] + nu_th) + 1.0 / (cf.mu[b2] + nu_th)) +
                      ce * (1.0 / (cf.mu[a] + nu_E) + 1.0 / (cf.mu[b2] + nu_E));
      }
    StormTable tab = storm_table(eb, thb);
    cf.lam_s = p.at("storm_rate") * (1.0 + p.at("storm_seas") * c) / HOURS_PER_YEAR;
    const double n = double(nsamp);
    cf.md.assign(nm, 0.0);
    cf.mu_u.assign(nm, 0.0);
    cf.mdd = Mat(nm, nm);
    cf.mdu = Mat(nm, nm);
    cf.muu = Mat(nm, nm);
    double k3[4] = {0, 0, 0, 0};
    std::vector<double> d(nm), u(nm);
    for (size_t s = 0; s < nsamp; ++s) {
      interp(tab, HP[ip][s], TAU[ip][s], TH[ip][s], d.data(), u.data());
      for (int a = 0; a < nm; ++a) {
        cf.md[a] += d[a];
        cf.mu_u[a] += u[a];
        double* rdd = &cf.mdd.v[size_t(a) * nm];
        double* rdu = &cf.mdu.v[size_t(a) * nm];
        double* ruu = &cf.muu.v[size_t(a) * nm];
        for (int b2 = 0; b2 < nm; ++b2) {
          rdd[b2] += d[a] * d[b2];
          rdu[b2] += d[a] * u[b2];
          ruu[b2] += u[a] * u[b2];
        }
      }
      const double dA = d[0], uA = u[0];
      k3[0] += dA * dA * dA;
      k3[1] += dA * dA * uA;
      k3[2] += dA * uA * uA;
      k3[3] += uA * uA * uA;
    }
    for (int a = 0; a < nm; ++a) { cf.md[a] /= n; cf.mu_u[a] /= n; }
    for (auto& x : cf.mdd.v) x /= n;
    for (auto& x : cf.mdu.v) x /= n;
    for (auto& x : cf.muu.v) x /= n;
    for (int q = 0; q < 4; ++q) cf.j3[q] = k3[q] / n;
    coef[ip] = std::move(cf);
    tabs[ip] = Tab{std::move(tab), thb, sig_s, coef[ip].lam_s * HOURS_PER_YEAR};
  });
}

void Sheltered::advance(const Coef& cf, std::vector<double>& m, Mat& P, double& T3, double dt, int nsub) {
  const size_t nm = m.size();
  const double h = dt / nsub, lam = cf.lam_s;
  std::vector<double> e1(nm), f1(nm);
  Mat e2(nm, nm), f2(nm, nm);
  for (size_t i = 0; i < nm; ++i) {
    const double r1 = cf.mu[i] + lam * (1.0 - cf.md[i]);
    e1[i] = std::exp(-r1 * h);
    f1[i] = r1 > 0 ? -std::expm1(-r1 * h) / r1 : h;
    for (size_t j = 0; j < nm; ++j) {
      const double r2 = cf.mu[i] + cf.mu[j] + lam * (1.0 - cf.mdd(i, j));
      e2(i, j) = std::exp(-r2 * h);
      f2(i, j) = r2 > 0 ? -std::expm1(-r2 * h) / r2 : h;
    }
  }
  const double r3 = 3.0 * cf.mu[0] + lam * (1.0 - cf.j3[0]);
  const double e3 = std::exp(-r3 * h), f3 = -std::expm1(-r3 * h) / r3;
  Mat GP(nm, nm);
  std::vector<double> Gm(nm);
  for (int it = 0; it < nsub; ++it) {
    const double s3 = 3.0 * cf.F[0] * P(0, 0) + 3.0 * cf.Q(0, 0) * m[0] +
                      lam * (3.0 * cf.j3[1] * P(0, 0) + 3.0 * cf.j3[2] * m[0] + cf.j3[3]);
    T3 = T3 * e3 + s3 * f3;
    // GP = Goff @ P
    std::fill(GP.v.begin(), GP.v.end(), 0.0);
    for (size_t i = 0; i < nm; ++i) {
      double* gr = &GP.v[i * nm];
      for (size_t k = 0; k < nm; ++k) {
        const double g = cf.Goff(i, k);
        const double* pr = &P.v[k * nm];
        for (size_t j = 0; j < nm; ++j) gr[j] += g * pr[j];
      }
    }
    for (size_t i = 0; i < nm; ++i) {
      double s = 0.0;
      for (size_t k = 0; k < nm; ++k) s += cf.Goff(i, k) * m[k];
      Gm[i] = s;
    }
    for (size_t i = 0; i < nm; ++i)
      for (size_t j = 0; j < nm; ++j) {
        const double src = cf.F[i] * m[j] + m[i] * cf.F[j] + cf.Q(i, j) - GP(i, j) - GP(j, i) +
                           lam * (cf.muu(i, j) + m[i] * cf.mdu(i, j) + m[j] * cf.mdu(j, i));
        P(i, j) = P(i, j) * e2(i, j) + src * f2(i, j);
      }
    for (size_t i = 0; i < nm; ++i) m[i] = m[i] * e1[i] + (cf.F[i] - Gm[i] + lam * cf.mu_u[i]) * f1[i];
  }
}

void Sheltered::moments(int ncycle) {
  const int nph = (int)co.size();
  const double dt = HOURS_PER_YEAR / nph;
  std::vector<double> m(nm, 0.0);
  Mat P = Mat::eye(nm);
  double T3 = 0.0;
  ms = Mat(nph, nm);
  Cs.assign(nph, Mat(nm, nm));
  skew.assign(nph, 0.0);
  for (int cyc = 0; cyc < ncycle; ++cyc)
    for (int i = 0; i < nph; ++i) {
      advance(coef[i], m, P, T3, dt);
      for (int k = 0; k < nm; ++k) ms(i, k) = m[k];
      Cs[i] = P - outer(m, m);
      const double v0 = Cs[i](0, 0);
      skew[i] = (T3 - 3.0 * m[0] * v0 - m[0] * m[0] * m[0]) / std::pow(v0, 1.5);
    }
}

void Sheltered::profile(std::vector<double>& mean, std::vector<double>& sd) const {
  const int nph = (int)ms.r;
  Mat Sm(nph, N), var(nph, N);
  for (int q = 0; q < nph; ++q)
    for (int i = 0; i < N; ++i) {
      double s = 0.0, v = 0.0;
      for (int k = 0; k < nm; ++k) {
        s += ms(q, k) * V(i, k);
        double t = 0.0;
        for (int l = 0; l < nm; ++l) t += Cs[q](k, l) * V(i, l);
        v += V(i, k) * t;
      }
      Sm(q, i) = s;
      var(q, i) = v;
    }
  mean.assign(N, 0.0);
  sd.assign(N, 0.0);
  for (int i = 0; i < N; ++i) {
    double sm = 0.0, sv = 0.0;
    for (int q = 0; q < nph; ++q) { sm += Sm(q, i); sv += var(q, i); }
    const double m = sm / nph;
    double s2 = 0.0;
    for (int q = 0; q < nph; ++q) s2 += (Sm(q, i) - m) * (Sm(q, i) - m);
    mean[i] = m;
    sd[i] = std::sqrt(sv / nph + s2 / nph);
  }
}

// ---------------------------------------------------------------- sampling of storm crossings
Draws Sheltered::draw_phase(int i, size_t nsamp, Pcg64& rng) const {
  const Tab& tb = tabs[i];
  Draws dr;
  dr.n = nsamp;
  dr.lam = tb.lam_y;
  std::vector<double> hp, tau;
  sample_storms(nsamp, rng, hp, tau);
  std::vector<double> th(nsamp);
  for (auto& x : th) x = tb.thb + tb.sig_s * rng.normal();
  dr.d.resize(nsamp * nm);
  dr.u.resize(nsamp * nm);
  for (size_t s = 0; s < nsamp; ++s) interp(tb.tab, hp[s], tau[s], th[s], &dr.d[s * nm], &dr.u[s * nm]);
  dr.Z.resize(nsamp * nm);
  for (auto& z : dr.Z) z = rng.normal();
  return dr;
}

CrossOut Sheltered::cross(const Draws& dr, const std::vector<double>& m, const Mat& C, const double* gam, size_t n,
                          bool keep_x1) const {
  if (n == 0 || n > dr.n) n = dr.n;
  double c00;
  const std::vector<double> FT = factor_T(C, c00);
  const double sd0 = std::sqrt(c00);
  CrossOut o;
  o.Mpre.resize(n);
  o.Mpost.resize(n);
  o.imin.resize(n);
  if (keep_x1) o.x1 = Mat(n, nm);
  std::vector<double> x0(nm), x1(nm), S0(N), S1(N);
  for (size_t s = 0; s < n; ++s) {
    std::fill(x0.begin(), x0.end(), 0.0);
    const double* z = &dr.Z[s * nm];
    for (int k = 0; k < nm; ++k) {
      const double zk = z[k];
      const double* f = &FT[size_t(k) * nm];
      for (int a = 0; a < nm; ++a) x0[a] += zk * f[a];
    }
    if (gam) x0[0] = sd0 * an::wh(x0[0] / sd0, *gam);
    const double* d = &dr.d[s * nm];
    const double* u = &dr.u[s * nm];
    for (int a = 0; a < nm; ++a) {
      x0[a] += m[a];
      x1[a] = d[a] * x0[a] + u[a];
    }
    std::fill(S0.begin(), S0.end(), 0.0);
    std::fill(S1.begin(), S1.end(), 0.0);
    for (int k = 0; k < nm; ++k) {
      const double a0 = x0[k], a1 = x1[k];
      const double* v = &VT_[size_t(k) * N];
      for (int i = 0; i < N; ++i) {
        S0[i] += a0 * v[i];
        S1[i] += a1 * v[i];
      }
    }
    double m0 = S0[0], m1 = S1[0];
    int i1 = 0;
    for (int i = 1; i < N; ++i) {
      m0 = std::min(m0, S0[i]);
      if (S1[i] < m1) { m1 = S1[i]; i1 = i; }
    }
    o.Mpre[s] = m0;
    o.Mpost[s] = m1;
    o.imin[s] = i1;
    if (keep_x1) std::copy(x1.begin(), x1.end(), &o.x1.v[s * nm]);
  }
  return o;
}

std::vector<double> Sheltered::hazard(const std::vector<double>& barrier, const std::vector<double>& loc_barriers,
                                      Nd<double>* loc, size_t nsamp, uint64_t seed, bool use_skew, int nrep) const {
  const int nph = (int)tabs.size();
  const size_t nb = barrier.size(), nl = loc_barriers.size();
  std::vector<std::vector<double>> part(size_t(nrep) * nph);
  std::vector<std::vector<double>> lpart(size_t(nrep) * nph);
  tbb::parallel_for(0, nrep * nph, [&](int task) {
    const int rep = task / nph, i = task % nph;
    Pcg64 rng(phase_seed(seed + 1000 * uint64_t(rep), i));
    Draws dr = draw_phase(i, nsamp, rng);
    std::vector<double> m(&ms.v[size_t(i) * nm], &ms.v[size_t(i + 1) * nm]);
    CrossOut c = cross(dr, m, Cs[i], use_skew ? &skew[i] : nullptr, 0, false);
    std::vector<double> a = c.Mpost, mx(nsamp);
    for (size_t s = 0; s < nsamp; ++s) mx[s] = std::max(c.Mpost[s], c.Mpre[s]);
    std::sort(a.begin(), a.end());
    std::sort(mx.begin(), mx.end());
    std::vector<double>& o = part[task];
    o.resize(nb);
    for (size_t j = 0; j < nb; ++j) {
      const double x = -barrier[j];
      const double cnt = double(std::upper_bound(a.begin(), a.end(), x) - a.begin()) -
                         double(std::upper_bound(mx.begin(), mx.end(), x) - mx.begin());
      o[j] = dr.lam * cnt / double(nsamp);
    }
    if (loc) {
      std::vector<double>& lo = lpart[task];
      lo.assign(nl * N, 0.0);
      for (size_t j = 0; j < nl; ++j) {
        std::vector<long> bc(N, 0);
        for (size_t s = 0; s < nsamp; ++s)
          if (c.Mpost[s] < -loc_barriers[j] && c.Mpre[s] >= -loc_barriers[j]) ++bc[c.imin[s]];
        for (int k = 0; k < N; ++k) lo[j * N + k] = dr.lam * double(bc[k]) / double(nsamp);
      }
    }
  });
  std::vector<double> out(nb, 0.0);
  if (loc) *loc = Nd<double>({nl, (size_t)N}, 0.0);
  for (int task = 0; task < nrep * nph; ++task) {
    for (size_t j = 0; j < nb; ++j) out[j] += part[task][j];
    if (loc)
      for (size_t q = 0; q < nl * N; ++q) loc->v[q] += lpart[task][q];
  }
  for (auto& x : out) x /= double(nph * nrep);
  if (loc)
    for (auto& x : loc->v) x /= double(nph * nrep);
  return out;
}

an::ClumpResult Sheltered::clump_excess(const std::vector<double>& barriers, double years_fwd, size_t nsamp, size_t nfw,
                                        uint64_t seed, int stride, int min_cond, int sub) const {
  const int nph = (int)co.size();
  const int nfwd = int(std::round(years_fwd * nph)) * sub;
  const double dt_h = HOURS_PER_YEAR / nph / sub, dt_y = 1.0 / nph / sub;
  const size_t nb = barriers.size();
  auto msv = [&](int i) { return std::vector<double>(&ms.v[size_t(i) * nm], &ms.v[size_t(i + 1) * nm]); };
  std::vector<Draws> drs(nph);
  std::vector<CrossOut> base(nph);
  Nd<double> L0({(size_t)nph, nb}), L0s({(size_t)nph, nb});
  tbb::parallel_for(0, nph, [&](int k) {
    Pcg64 rng(phase_seed(seed, k));
    Draws dr = draw_phase(k, nsamp, rng);
    CrossOut c = cross(dr, msv(k), Cs[k], &skew[k], 0, k % stride == 0);
    for (size_t j = 0; j < nb; ++j) {
      const double bj = barriers[j];
      size_t h = 0, hs = 0;
      for (size_t s = 0; s < nsamp; ++s) {
        const bool hit = (c.Mpost[s] < -bj) && (c.Mpre[s] >= -bj);
        h += hit;
        if (s < nfw) hs += hit;
      }
      L0(k, j) = dr.lam * double(h) / double(nsamp);
      L0s(k, j) = dr.lam * double(hs) / double(std::min(nfw, nsamp));
    }
    if (k % stride == 0) base[k] = std::move(c);
    // the forward crossings use the first nfw draws only
    dr.n = std::min(nfw, nsamp);
    dr.Z.resize(dr.n * nm);
    dr.d.resize(dr.n * nm);
    dr.u.resize(dr.n * nm);
    drs[k] = std::move(dr);
  });
  std::vector<int> starts;
  for (int i = 0; i < nph; i += stride) starts.push_back(i);
  Nd<double> nus({starts.size(), nb}, NaN);
  tbb::parallel_for(size_t(0), starts.size() * nb, [&](size_t task) {
    const int i = starts[task / nb];
    const size_t j = task % nb;
    const double bj = barriers[j];
    const CrossOut& c = base[i];
    std::vector<double> m_(nm, 0.0);
    Mat P_(nm, nm);
    double T_ = 0.0;
    size_t cnt = 0;
    for (size_t s = 0; s < c.Mpre.size(); ++s) {
      if (!((c.Mpost[s] < -bj) && (c.Mpre[s] >= -bj))) continue;
      ++cnt;
      const double* r = &c.x1.v[s * nm];
      for (int a = 0; a < nm; ++a) {
        m_[a] += r[a];
        double* pr = &P_.v[size_t(a) * nm];
        for (int b2 = 0; b2 < nm; ++b2) pr[b2] += r[a] * r[b2];
      }
      T_ += r[0] * r[0] * r[0];
    }
    if ((int)cnt < min_cond) return;
    for (auto& v : m_) v /= double(cnt);
    for (auto& v : P_.v) v /= double(cnt);
    T_ /= double(cnt);
    double nu = -0.5 * L0s(i, j) * dt_y;
    for (int k = 1; k <= nfwd; ++k) {
      const int phk = (i + k / sub) % nph;
      advance(coef[(i + (k - 1) / sub) % nph], m_, P_, T_, dt_h, std::max(40 / sub, 8));
      Mat C_ = P_ - outer(m_, m_);
      const double v0 = std::max(C_(0, 0), 1e-12);
      const double gam = (T_ - 3.0 * m_[0] * v0 - m_[0] * m_[0] * m_[0]) / std::pow(v0, 1.5);
      CrossOut a = cross(drs[phk], m_, C_, &gam, nfw, false);
      size_t h = 0;
      for (size_t s = 0; s < a.Mpre.size(); ++s) h += (a.Mpost[s] < -bj) && (a.Mpre[s] >= -bj);
      const double rc = drs[phk].lam * double(h) / double(a.Mpre.size());
      nu += (k == nfwd ? 0.5 : 1.0) * (rc - L0s(phk, j)) * dt_y;
    }
    nus(task / nb, j) = nu;
  });
  std::vector<double> num(nb, 0.0), den(nb, 0.0);
  for (size_t ib = 0; ib < starts.size(); ++ib)
    for (size_t j = 0; j < nb; ++j)
      if (!std::isnan(nus(ib, j))) {
        num[j] += L0(starts[ib], j) * nus(ib, j);
        den[j] += L0(starts[ib], j);
      }
  an::ClumpResult r;
  for (size_t j = 0; j < nb; ++j) {
    r.nu.push_back(den[j] > 0 ? num[j] / std::max(den[j], 1e-300) : NaN);
    double s = 0.0;
    for (int k = 0; k < nph; ++k) s += L0(k, j);
    r.L0.push_back(s / nph);
  }
  return r;
}

}  // namespace coast::code::ash

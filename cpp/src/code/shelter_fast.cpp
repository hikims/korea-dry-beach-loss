#include "coast/code/shelter_fast.hpp"

#include <tbb/parallel_for.h>

#include <algorithm>
#include <cmath>

namespace coast::code {

ShelterStepper::ShelterStepper(int N_, double dy_, const Coefs& c_, double cfl_, double eps2_)
    : N(N_), dy(dy_), cfl(cfl_), eps2(eps2_), c(c_), Q(N_ + 1, 0.0), dH(N_), pa(N_), qa(N_), El(N_), sEl(N_) {}

int ShelterStepper::step(double* S, const double* Kd, double E, double phi, double B, double dB, double dtf) {
  const double E54 = std::pow(E, 1.25);
  const double sqE = std::sqrt(E);
  const double Dmax = 2.0 * c.kappa * E54 / c.Dc;
  int nsub = int(std::ceil(dtf * Dmax / (cfl * dy * dy)));
  if (nsub < 1) nsub = 1;
  const double dt = dtf / nsub;
  const double dBs = dB / nsub;
  const double kE = c.kappa * E54;
  for (int j = 1; j < N; ++j) {
    const double kf = 0.5 * (Kd[j - 1] + Kd[j]);
    dH[j] = 4.0 * sqE * (Kd[j] - Kd[j - 1]) / dy;
    pa[j] = phi * std::pow(kf, 0.38);
    qa[j] = kE * std::pow(kf, 2.5);
  }
  for (int i = 0; i < N; ++i) {
    El[i] = E * Kd[i] * Kd[i];
    sEl[i] = std::sqrt(El[i]);
  }
  const double Ddy = c.Dc * dy;
  for (int k = 0; k < nsub; ++k) {
    const double Bk = B + k * dBs;
    Q[0] = 0.0;
    Q[N] = 0.0;
    for (int j = 1; j < N; ++j) {
      const double ang = pa[j] - std::atan((S[j] - S[j - 1]) / dy);
      Q[j] = qa[j] * (std::sin(2.0 * ang) - eps2 * std::cos(ang) * dH[j]);
    }
    for (int i = 0; i < N; ++i) {
      const double dE = El[i] - (c.a * (S[i] + Bk) + c.b);
      const double cc = dE > 0.0 ? c.c_ero : c.c_acc;
      S[i] += dt * (-(Q[i + 1] - Q[i]) / Ddy + cc * sEl[i] * dE) - dBs;
    }
  }
  return nsub;
}

Nd<double> solve_single_sh_fast(const std::vector<double>& S0, const std::vector<double>& E,
                                const std::vector<double>& phi, const std::vector<double>& Barr, double dtf, double dy,
                                const Coefs& c, double cfl, int every, double ell, double tan_beta, int mode,
                                double eps2) {
  const int nsteps = (int)E.size(), N = (int)S0.size();
  std::vector<double> S = S0, Kd(N, 1.0), psi0, psiL;
  ray_angles(N, N * dy, ell, psi0, psiL);
  ShelterStepper st(N, dy, c, cfl, eps2);
  const int nout = nsteps / every;
  Nd<double> out({(size_t)nout, (size_t)N});
  for (int n = 0; n < nsteps; ++n) {
    kd_profile(Kd.data(), N, E[n], phi[n], psi0.data(), psiL.data(), ell, tan_beta, mode);
    st.step(S.data(), Kd.data(), E[n], phi[n], Barr[n], Barr[n + 1] - Barr[n], dtf);
    if ((n + 1) % every == 0) std::copy(S.begin(), S.end(), out.row((n + 1) / every - 1));
  }
  return out;
}

EnsembleShOut run_ensemble_sh_fast(int M, int nyears, int spin_years, int seed0, int N, double L, const Coefs& c,
                                   double dtf, const WaveVec& w, double cfl, double ell, double tan_beta, int mode,
                                   double eps2) {
  const int spd = STEPS_PER_DAY;
  const int steps_y = int(HOURS_PER_YEAR / dtf);
  const int nspin = spin_years * steps_y, nrec = nyears * steps_y, nsteps = nspin + nrec;
  const int ndays = nrec / spd;
  const double dy = L / N;
  EnsembleShOut o;
  o.mean = Nd<float>({(size_t)M, (size_t)ndays});
  o.smin = Nd<float>({(size_t)M, (size_t)ndays});
  o.imin = Nd<int16_t>({(size_t)M, (size_t)ndays});
  o.prof = Nd<double>({(size_t)M, (size_t)N}, 0.0);
  o.prof2 = Nd<double>({(size_t)M, (size_t)N}, 0.0);
  std::vector<double> psi0, psiL;
  ray_angles(N, L, ell, psi0, psiL);
  tbb::parallel_for(0, M, [&](int m) {
    Forcing f = make_forcing(nsteps, dtf, uint32_t(seed0 + m), w, nullptr, nullptr, -nspin * dtf);
    std::vector<double> S(N, 0.0), Kd(N, 1.0);
    ShelterStepper st(N, dy, c, cfl, eps2);
    double* prof = o.prof.row(m);
    double* prof2 = o.prof2.row(m);
    double dmin = 1e30;
    int dimin = 0;
    for (int n = 0; n < nsteps; ++n) {
      kd_profile(Kd.data(), N, f.E[n], f.phi[n], psi0.data(), psiL.data(), ell, tan_beta, mode);
      st.step(S.data(), Kd.data(), f.E[n], f.phi[n], 0.0, 0.0, dtf);
      if (n >= nspin) {
        const int r = n - nspin;
        for (int i = 0; i < N; ++i) {
          prof[i] += S[i];
          prof2[i] += S[i] * S[i];
          if (S[i] < dmin) { dmin = S[i]; dimin = i; }
        }
        if ((r + 1) % spd == 0) {
          const int d = (r + 1) / spd - 1;
          if (d < ndays) {
            double sm = 0.0;
            for (int i = 0; i < N; ++i) sm += S[i];
            o.mean(m, d) = float(sm / N);
            o.smin(m, d) = float(dmin);
            o.imin(m, d) = int16_t(dimin);
          }
          dmin = 1e30;
          dimin = 0;
        }
      }
    }
    for (int i = 0; i < N; ++i) {
      prof[i] /= nrec;
      prof2[i] /= nrec;
    }
  });
  return o;
}

}  // namespace coast::code

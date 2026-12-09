#include "coast/model.hpp"

#include <tbb/parallel_for.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "coast/rng.hpp"

namespace coast {

// ---------------------------------------------------------------- parameters
double& Params::operator[](const std::string& k) {
  for (auto& x : kv)
    if (x.first == k) return x.second;
  kv.emplace_back(k, 0.0);
  return kv.back().second;
}
double Params::at(const std::string& k) const {
  for (auto& x : kv)
    if (x.first == k) return x.second;
  throw std::runtime_error("missing parameter " + k);
}
bool Params::has(const std::string& k) const {
  for (auto& x : kv)
    if (x.first == k) return true;
  return false;
}
Json Params::to_json() const {
  Json j = Json::object();
  static const char* ints[] = {"N"};
  for (auto& x : kv) {
    bool is_int = false;
    for (auto n : ints) is_int |= (x.first == n);
    j[x.first] = is_int ? Json((long long)x.second) : Json(x.second);
  }
  return j;
}
Params Params::from_json(const Json& j) {
  Params p;
  for (auto& kv : j.items())
    if (kv.second.is_number()) p[kv.first] = kv.second.num();
  return p;
}
Params Params::defaults() {
  Params p;
  p.kv = {{"L", 2000.0}, {"N", 40}, {"Dc", 8.0}, {"kappa", 5000.0},
          {"a", -0.009}, {"b", 0.07}, {"c_ero", -0.2}, {"c_acc", -0.13},
          {"tan_beta", 1.0 / 50.0}, {"alpha_slr", 3.4e-3}, {"T_ref", 0.1}, {"dtf", 3.0},
          {"hs_med", 0.8}, {"hs_seas", 0.3}, {"hs_sig", 0.35}, {"hs_tau", 48.0},
          {"storm_rate", 10.0}, {"storm_seas", 0.5}, {"storm_hs0", 2.5}, {"storm_hs_scale", 0.6},
          {"storm_dur_min", 12.0}, {"storm_dur_max", 36.0}, {"storm_hs_max", 7.0},
          {"phi_seas", 1.5}, {"phi_sig", 2.0}, {"phi_tau", 72.0}, {"phi_storm_sig", 3.0}, {"phi_clip", 40.0}};
  return p;
}

WaveVec wave_vector(const Params& p) {
  const double d2r = PI / 180.0;
  return {p.at("hs_med"), p.at("hs_seas"), p.at("hs_sig"), p.at("hs_tau"),
          p.at("storm_rate"), p.at("storm_seas"), p.at("storm_hs0"), p.at("storm_hs_scale"),
          p.at("storm_dur_min"), p.at("storm_dur_max"),
          p.at("phi_seas") * d2r, p.at("phi_sig") * d2r, p.at("phi_tau"),
          p.at("phi_storm_sig") * d2r, p.at("phi_clip") * d2r, p.at("storm_hs_max")};
}

// ---------------------------------------------------------------- forcing
Forcing make_forcing(int nsteps, double dtf, uint32_t seed, const WaveVec& w, const double* rate_fac,
                     const double* int_fac, double t_offset) {
  NumbaRandom rng(seed);
  const double hs_med = w[0], hs_seas = w[1], hs_sig = w[2], hs_tau = w[3];
  const double lam0 = w[4], lam_seas = w[5], hs0 = w[6], hs_scale = w[7];
  const double dmin = w[8], dmax = w[9];
  const double phi_seas = w[10], phi_sig = w[11], phi_tau = w[12], phi_ssig = w[13], phi_clip = w[14];
  const double hs_max = w[15];
  const double two_pi = 2.0 * PI;
  std::vector<double> Eb(nsteps), pb(nsteps), Es(nsteps, 0.0), Esp(nsteps, 0.0);
  const int ncat_max = int(60.0 * nsteps * dtf / HOURS_PER_YEAR) + 100;
  Forcing f;
  f.cat.reserve(ncat_max);
  const double rx = std::exp(-dtf / hs_tau);
  const double sx = hs_sig * std::sqrt(1.0 - rx * rx);
  const double rp = std::exp(-dtf / phi_tau);
  const double sp = phi_sig * std::sqrt(1.0 - rp * rp);
  double x = hs_sig * rng.normal();
  double ph = phi_sig * rng.normal();
  for (int n = 0; n < nsteps; ++n) {
    const double t = t_offset + n * dtf;
    const double season = std::cos(two_pi * t / HOURS_PER_YEAR);
    const double hs = hs_med * std::exp(hs_seas * season + x);
    Eb[n] = hs * hs / 16.0;
    const double pm = phi_seas * season;
    pb[n] = pm + ph;
    x = rx * x + sx * rng.normal();
    ph = rp * ph + sp * rng.normal();
    const double lam = lam0 * (1.0 + lam_seas * season) * (rate_fac ? rate_fac[n] : 1.0);
    if (rng.random() < lam * dtf / HOURS_PER_YEAR) {
      const double hp = std::min((hs0 + hs_scale * rng.exponential()) * (int_fac ? int_fac[n] : 1.0), hs_max);
      const double tau = (dmin + (dmax - dmin) * rng.random()) / 2.0;
      const double pstorm = pm + phi_ssig * rng.normal();
      const double t0 = t + 3.0 * tau;
      const double Ep = hp * hp / 16.0;
      if ((int)f.cat.size() < ncat_max) f.cat.push_back({t0, hp, tau, pstorm});
      const int n0 = std::max(0, int((t0 - 4.0 * tau - t_offset) / dtf));
      const int n1 = std::min(nsteps, int((t0 + 4.0 * tau - t_offset) / dtf) + 1);
      for (int m = n0; m < n1; ++m) {
        const double z = (t_offset + m * dtf - t0) / tau;
        const double e = Ep * std::exp(-0.5 * z * z);
        Es[m] += e;
        Esp[m] += e * pstorm;
      }
    }
  }
  f.E.resize(nsteps);
  f.phi.resize(nsteps);
  for (int n = 0; n < nsteps; ++n) {
    f.E[n] = Eb[n] + Es[n];
    double p = (Eb[n] * pb[n] + Esp[n]) / f.E[n];
    if (p > phi_clip) p = phi_clip;
    else if (p < -phi_clip) p = -phi_clip;
    f.phi[n] = p;
  }
  return f;
}

// ---------------------------------------------------------------- explicit finite-volume step
int step_block(double* S, double* Q, int N, double E, double phi, double B, double dB, double dtf, double dy,
               const Coefs& c, double cfl) {
  const double E54 = std::pow(E, 1.25);
  const double sqE = std::sqrt(E);
  const double Dmax = 2.0 * c.kappa * E54 / c.Dc;
  int nsub = int(std::ceil(dtf * Dmax / (cfl * dy * dy)));
  if (nsub < 1) nsub = 1;
  const double dt = dtf / nsub;
  const double dBs = dB / nsub;
  for (int k = 0; k < nsub; ++k) {
    const double Bk = B + k * dBs;
    Q[0] = 0.0;
    Q[N] = 0.0;
    for (int j = 1; j < N; ++j) {
      const double s = (S[j] - S[j - 1]) / dy;
      Q[j] = c.kappa * E54 * std::sin(2.0 * (phi - std::atan(s)));
    }
    for (int i = 0; i < N; ++i) {
      const double dE = E - (c.a * (S[i] + Bk) + c.b);
      const double cc = dE > 0.0 ? c.c_ero : c.c_acc;
      S[i] += dt * (-(Q[i + 1] - Q[i]) / (c.Dc * dy) + cc * sqE * dE) - dBs;
    }
  }
  return nsub;
}

Nd<double> solve_single(const std::vector<double>& S0, const std::vector<double>& E, const std::vector<double>& phi,
                        const std::vector<double>& Barr, double dtf, double dy, const Coefs& c, double cfl, int every) {
  const int nsteps = (int)E.size(), N = (int)S0.size();
  std::vector<double> S = S0, Q(N + 1, 0.0);
  const int nout = nsteps / every;
  Nd<double> out({(size_t)nout, (size_t)N});
  for (int n = 0; n < nsteps; ++n) {
    step_block(S.data(), Q.data(), N, E[n], phi[n], Barr[n], Barr[n + 1] - Barr[n], dtf, dy, c, cfl);
    if ((n + 1) % every == 0) std::copy(S.begin(), S.end(), out.row((n + 1) / every - 1));
  }
  return out;
}

EnsembleOut run_ensemble(int M, int nyears, int spin_years, int seed0, int N, double L, const Coefs& c, double dtf,
                         const WaveVec& w, const std::vector<double>& rate_fac_y, const std::vector<double>& int_fac_y,
                         double cfl) {
  const int spd = STEPS_PER_DAY;
  const int steps_y = int(HOURS_PER_YEAR / dtf);
  const int nspin = spin_years * steps_y, nrec = nyears * steps_y, nsteps = nspin + nrec;
  const int ndays = nrec / spd;
  const double dy = L / N;
  EnsembleOut o;
  o.mean = Nd<float>({(size_t)M, (size_t)ndays});
  o.smin = Nd<float>({(size_t)M, (size_t)ndays});
  o.amp1 = Nd<float>({(size_t)M, (size_t)ndays});
  o.imin = Nd<int16_t>({(size_t)M, (size_t)ndays});
  o.field0 = Nd<float>({(size_t)ndays, (size_t)N});
  std::vector<double> cosb(N);
  for (int i = 0; i < N; ++i) cosb[i] = std::cos(PI * (i + 0.5) / N);
  tbb::parallel_for(0, M, [&](int m) {
    std::vector<double> rf(nsteps, 1.0), itf(nsteps, 1.0);
    for (int n = 0; n < nrec; ++n) {
      const int yi = std::min(n / steps_y, nyears - 1);
      rf[nspin + n] = rate_fac_y[yi];
      itf[nspin + n] = int_fac_y[yi];
    }
    Forcing f = make_forcing(nsteps, dtf, uint32_t(seed0 + m), w, rf.data(), itf.data(), -nspin * dtf);
    std::vector<double> S(N, 0.0), Q(N + 1, 0.0);
    double dmin = 1e30;
    int dimin = 0;
    for (int n = 0; n < nsteps; ++n) {
      step_block(S.data(), Q.data(), N, f.E[n], f.phi[n], 0.0, 0.0, dtf, dy, c, cfl);
      if (n >= nspin) {
        const int r = n - nspin;
        for (int i = 0; i < N; ++i)
          if (S[i] < dmin) { dmin = S[i]; dimin = i; }
        if ((r + 1) % spd == 0) {
          const int d = (r + 1) / spd - 1;
          if (d < ndays) {
            double sm = 0.0, a1 = 0.0;
            for (int i = 0; i < N; ++i) {
              sm += S[i];
              a1 += S[i] * cosb[i];
            }
            o.mean(m, d) = float(sm / N);
            o.amp1(m, d) = float(2.0 * a1 / N);
            o.smin(m, d) = float(dmin);
            o.imin(m, d) = int16_t(dimin);
            if (m == 0)
              for (int i = 0; i < N; ++i) o.field0(d, i) = float(S[i]);
          }
          dmin = 1e30;
          dimin = 0;
        }
      }
    }
  });
  return o;
}

// ---------------------------------------------------------------- sheltering
double kd_of_delta(double delta_deg, bool smooth) {
  if (delta_deg >= 0.0) {
    const double k = 0.7 - 0.0077 * std::min(delta_deg, 90.0);
    return k > 0.02 ? k : 0.02;
  }
  const double ad = -delta_deg;
  if (ad > 90.0) return 1.0;
  const double k1 = 0.7 + 0.37 * std::sin(ad * D2R);
  const double k2 = 0.83 + 0.17 * std::sin(ad * D2R);
  if (smooth) {
    if (ad <= 30.0) return k1;
    if (ad >= 50.0) return k2;
    const double x = (ad - 30.0) / 20.0;
    const double wgt = x * x * (3.0 - 2.0 * x);
    return (1.0 - wgt) * k1 + wgt * k2;
  }
  return ad <= 40.0 ? k1 : k2;
}

double tip_angle(double E, double phi, double ell, double tan_beta) {
  const double hb = 4.0 * std::sqrt(E) / GAMMA_B;
  const double g = std::sqrt(std::max(ell * tan_beta / hb, 1.0));
  const double th = g * phi;
  const double lim = 60.0 * D2R;
  return std::min(std::max(th, -lim), lim);
}

void kd_profile(double* Kd, int N, double E, double phi, const double* psi0, const double* psiL, double ell,
                double tan_beta, int mode) {
  if (mode == 0) {
    for (int i = 0; i < N; ++i) Kd[i] = 1.0;
    return;
  }
  const double th = tip_angle(E, phi, ell, tan_beta) / D2R;
  for (int i = 0; i < N; ++i) {
    double k0 = kd_of_delta(th - psi0[i], mode == 3);
    double kL = kd_of_delta(-th - psiL[i], mode == 3);
    if (mode == 2) {
      if (th >= 0.0) kL = 1.0;
      else k0 = 1.0;
    }
    Kd[i] = k0 * kL;
  }
}

void ray_angles(int N, double L, double ell, std::vector<double>& psi0, std::vector<double>& psiL) {
  psi0.assign(N, 0.0);
  psiL.assign(N, 0.0);
  const double dy = L / N;
  for (int i = 0; i < N; ++i) {
    const double y = (i + 0.5) * dy;
    psi0[i] = ell > 0.0 ? std::atan(y / ell) / D2R : 90.0;
    psiL[i] = ell > 0.0 ? std::atan((L - y) / ell) / D2R : 90.0;
  }
}

int step_block_sh(double* S, double* Q, const double* Kd, int N, double E, double phi, double B, double dB, double dtf,
                  double dy, const Coefs& c, double cfl, double eps2) {
  const double E54 = std::pow(E, 1.25);
  const double sqE = std::sqrt(E);
  const double Dmax = 2.0 * c.kappa * E54 / c.Dc;
  int nsub = int(std::ceil(dtf * Dmax / (cfl * dy * dy)));
  if (nsub < 1) nsub = 1;
  const double dt = dtf / nsub;
  const double dBs = dB / nsub;
  for (int k = 0; k < nsub; ++k) {
    const double Bk = B + k * dBs;
    Q[0] = 0.0;
    Q[N] = 0.0;
    for (int j = 1; j < N; ++j) {
      const double kf = 0.5 * (Kd[j - 1] + Kd[j]);
      const double dH = 4.0 * sqE * (Kd[j] - Kd[j - 1]) / dy;
      const double ang = phi * std::pow(kf, 0.38) - std::atan((S[j] - S[j - 1]) / dy);
      Q[j] = c.kappa * E54 * std::pow(kf, 2.5) * (std::sin(2.0 * ang) - eps2 * std::cos(ang) * dH);
    }
    for (int i = 0; i < N; ++i) {
      const double El = E * Kd[i] * Kd[i];
      const double dE = El - (c.a * (S[i] + Bk) + c.b);
      const double cc = dE > 0.0 ? c.c_ero : c.c_acc;
      S[i] += dt * (-(Q[i + 1] - Q[i]) / (c.Dc * dy) + cc * std::sqrt(El) * dE) - dBs;
    }
  }
  return nsub;
}

Nd<double> solve_single_sh(const std::vector<double>& S0, const std::vector<double>& E, const std::vector<double>& phi,
                           const std::vector<double>& Barr, double dtf, double dy, const Coefs& c, double cfl, int every,
                           double ell, double tan_beta, int mode, double eps2) {
  const int nsteps = (int)E.size(), N = (int)S0.size();
  std::vector<double> S = S0, Q(N + 1, 0.0), Kd(N, 1.0), psi0, psiL;
  ray_angles(N, N * dy, ell, psi0, psiL);
  const int nout = nsteps / every;
  Nd<double> out({(size_t)nout, (size_t)N});
  for (int n = 0; n < nsteps; ++n) {
    kd_profile(Kd.data(), N, E[n], phi[n], psi0.data(), psiL.data(), ell, tan_beta, mode);
    step_block_sh(S.data(), Q.data(), Kd.data(), N, E[n], phi[n], Barr[n], Barr[n + 1] - Barr[n], dtf, dy, c, cfl, eps2);
    if ((n + 1) % every == 0) std::copy(S.begin(), S.end(), out.row((n + 1) / every - 1));
  }
  return out;
}

EnsembleShOut run_ensemble_sh(int M, int nyears, int spin_years, int seed0, int N, double L, const Coefs& c, double dtf,
                              const WaveVec& w, double cfl, double ell, double tan_beta, int mode, double eps2) {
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
    std::vector<double> S(N, 0.0), Q(N + 1, 0.0), Kd(N, 1.0);
    double* prof = o.prof.row(m);
    double* prof2 = o.prof2.row(m);
    double dmin = 1e30;
    int dimin = 0;
    for (int n = 0; n < nsteps; ++n) {
      kd_profile(Kd.data(), N, f.E[n], f.phi[n], psi0.data(), psiL.data(), ell, tan_beta, mode);
      step_block_sh(S.data(), Q.data(), Kd.data(), N, f.E[n], f.phi[n], 0.0, 0.0, dtf, dy, c, cfl, eps2);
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

// ---------------------------------------------------------------- re-ordered wave years
YearEnsembleOut year_ensemble(const Nd<double>& Ey, const Nd<double>& Py, const Nd<int64_t>& order, int N, double dy,
                              const Coefs& c, double dtf, int nspin) {
  const size_t M = order.dim(0), ntot = order.dim(1), nrec = ntot - nspin, ns = Ey.dim(1);
  YearEnsembleOut o;
  o.smin = Nd<float>({M, nrec, (size_t)N});
  o.smean = Nd<float>({M, nrec, (size_t)N});
  tbb::parallel_for(size_t(0), M, [&](size_t m) {
    std::vector<double> S(N, 0.0), Q(N + 1, 0.0), mn(N), sm(N);
    for (size_t y = 0; y < ntot; ++y) {
      const double* E = Ey.row(order(m, y));
      const double* P = Py.row(order(m, y));
      std::fill(mn.begin(), mn.end(), 1e30);
      std::fill(sm.begin(), sm.end(), 0.0);
      for (size_t n = 0; n < ns; ++n) {
        step_block(S.data(), Q.data(), N, E[n], P[n], 0.0, 0.0, dtf, dy, c, 0.4);
        for (int i = 0; i < N; ++i) {
          if (S[i] < mn[i]) mn[i] = S[i];
          sm[i] += S[i];
        }
      }
      if (y >= (size_t)nspin)
        for (int i = 0; i < N; ++i) {
          o.smin(m, y - nspin, i) = float(mn[i]);
          o.smean(m, y - nspin, i) = float(sm[i] / double(ns));
        }
    }
  });
  return o;
}

// ---------------------------------------------------------------- structures
Nd<float> ktable(const Nd<double>& Ey, const Nd<double>& Py, const Nd<double>& TH, const std::vector<Structure>& st,
                 int N, double dy, double tan_beta, int rule) {
  const size_t nwy = Ey.dim(0), ns = Ey.dim(1);
  Nd<float> K({nwy, ns, (size_t)N}, 1.0f);
  tbb::parallel_for(size_t(0), nwy, [&](size_t w) {
    for (size_t n = 0; n < ns; ++n) {
      const double hb = 4.0 * std::sqrt(Ey(w, n)) / GAMMA_B;
      float* Kr = K.row(w, n);
      for (const auto& s : st) {
        const double th = s.X * tan_beta > hb ? TH(s.depth_index, w, n) : Py(w, n) / D2R;
        for (int i = 0; i < N; ++i) {
          const double y = (i + 0.5) * dy;
          double k;
          if (s.type == 0) {
            if ((y - s.y1) * s.y2 <= 0.0) continue;
            k = kd_of_delta(s.y2 * th - std::atan(std::abs(y - s.y1) / s.X) / D2R, false);
          } else if (s.type == 1) {
            const double sg = y > s.y1 ? 1.0 : -1.0;
            k = kd_of_delta(sg * th - std::atan(std::abs(y - s.y1) / s.X) / D2R, false);
          } else {
            const double kl = kd_of_delta(-th - std::atan((s.y1 - y) / s.X) / D2R, false);
            const double kr = kd_of_delta(th - std::atan((y - s.y2) / s.X) / D2R, false);
            const double kd2 = rule == 1 ? kl * kl * kr * kr : std::min(1.0, kl * kl + kr * kr);
            k = std::sqrt(s.Kt * s.Kt + (1.0 - s.Kt * s.Kt) * kd2);
          }
          Kr[i] = float(double(Kr[i]) * k);
        }
      }
    }
  });
  return K;
}

void step_struct(double* S, double* Q, const double* Kd, int N, double E, double phi, double dtf, double dy,
                 double Dc, double kappa, double a, const double* barr, double ce, double ca, double cfl, double eps2,
                 const std::vector<int64_t>& gface, const std::vector<double>& glen, double tan_beta) {
  const double E54 = std::pow(E, 1.25);
  const double sqE = std::sqrt(E);
  const double Dmax = 2.0 * kappa * E54 / Dc;
  int nsub = int(std::ceil(dtf * Dmax / (cfl * dy * dy)));
  if (nsub < 1) nsub = 1;
  const double dt = dtf / nsub;
  const double hb = 4.0 * sqE / GAMMA_B;
  for (int k = 0; k < nsub; ++k) {
    Q[0] = 0.0;
    Q[N] = 0.0;
    for (int j = 1; j < N; ++j) {
      const double kf = 0.5 * (Kd[j - 1] + Kd[j]);
      const double dH = 4.0 * sqE * (Kd[j] - Kd[j - 1]) / dy;
      const double ang = phi * std::pow(kf, 0.38) - std::atan((S[j] - S[j - 1]) / dy);
      Q[j] = kappa * E54 * std::pow(kf, 2.5) * (std::sin(2.0 * ang) - eps2 * std::cos(ang) * dH);
    }
    for (size_t g = 0; g < gface.size(); ++g) Q[gface[g]] *= std::max(0.0, 1.0 - glen[g] * tan_beta / hb);
    for (int i = 0; i < N; ++i) {
      const double El = E * Kd[i] * Kd[i];
      const double dE = El - (a * S[i] + barr[i]);
      const double c = dE > 0.0 ? ce : ca;
      S[i] += dt * (-(Q[i + 1] - Q[i]) / (Dc * dy) + c * std::sqrt(El) * dE);
    }
  }
}

StructEnsembleOut struct_ensemble(const Nd<double>& Ey, const Nd<double>& Py, const Nd<float>& KA, const Nd<float>& KB,
                                  const Nd<int64_t>& order, const Nd<double>& S0, int kswitch, double dy, double Dc,
                                  double kappa, double a, const std::vector<double>& bA, const std::vector<double>& bB,
                                  double ce, double ca, double dtf, double eps2, const std::vector<int64_t>& gfA,
                                  const std::vector<double>& glA, const std::vector<int64_t>& gfB,
                                  const std::vector<double>& glB, double tan_beta, bool store) {
  const size_t M = order.dim(0), ny = order.dim(1), N = S0.dim(1), ns = Ey.dim(1);
  const size_t nst = store ? ny : 1;
  StructEnsembleOut o;
  o.smin = Nd<float>({M, nst, N});
  o.smean = Nd<float>({M, nst, N});
  o.Send = Nd<double>({M, N});
  tbb::parallel_for(size_t(0), M, [&](size_t m) {
    std::vector<double> S(S0.row(m), S0.row(m) + N), Q(N + 1, 0.0), Kd(N, 1.0), mn(N), sm(N);
    for (size_t y = 0; y < ny; ++y) {
      const size_t w = order(m, y);
      const double* E = Ey.row(w);
      const double* P = Py.row(w);
      const bool sw = (long long)y >= kswitch;
      std::fill(mn.begin(), mn.end(), 1e30);
      std::fill(sm.begin(), sm.end(), 0.0);
      for (size_t n = 0; n < ns; ++n) {
        const float* Kt = sw ? KB.row(w, n) : KA.row(w, n);
        for (size_t i = 0; i < N; ++i) Kd[i] = Kt[i];
        if (sw)
          step_struct(S.data(), Q.data(), Kd.data(), (int)N, E[n], P[n], dtf, dy, Dc, kappa, a, bB.data(), ce, ca, 0.4,
                      eps2, gfB, glB, tan_beta);
        else
          step_struct(S.data(), Q.data(), Kd.data(), (int)N, E[n], P[n], dtf, dy, Dc, kappa, a, bA.data(), ce, ca, 0.4,
                      eps2, gfA, glA, tan_beta);
        if (store)
          for (size_t i = 0; i < N; ++i) {
            if (S[i] < mn[i]) mn[i] = S[i];
            sm[i] += S[i];
          }
      }
      if (store)
        for (size_t i = 0; i < N; ++i) {
          o.smin(m, y, i) = float(mn[i]);
          o.smean(m, y, i) = float(sm[i] / double(ns));
        }
    }
    std::copy(S.begin(), S.end(), o.Send.row(m));
  });
  return o;
}

std::vector<double> xs_mean(const Nd<double>& Ey, const Nd<float>& K, double a, double b, double ce, double ca,
                            double dtf, int passes) {
  const size_t nwy = K.dim(0), ns = K.dim(1), N = K.dim(2);
  std::vector<double> out(N, 0.0);
  tbb::parallel_for(size_t(0), N, [&](size_t i) {
    double S = 0.0, acc = 0.0;
    for (int p = 0; p < passes; ++p)
      for (size_t w = 0; w < nwy; ++w)
        for (size_t n = 0; n < ns; ++n) {
          const double k = K(w, n, i);
          const double El = Ey(w, n) * k * k;
          const double dE = El - (a * S + b);
          const double c = dE > 0.0 ? ce : ca;
          S += dtf * c * std::sqrt(El) * dE;
          if (p == passes - 1) acc += S;
        }
    out[i] = acc / double(nwy * ns);
  });
  return out;
}

// ---------------------------------------------------------------- sea level helpers
std::vector<double> temperature_path(const std::vector<double>& years, double T_start, double T_end) {
  std::vector<double> T(years.size());
  const double y0 = years.front(), span = years.back() - years.front();
  for (size_t i = 0; i < years.size(); ++i) T[i] = T_start + (T_end - T_start) * (years[i] - y0) / span;
  return T;
}

std::pair<std::vector<double>, std::vector<double>> bruun_offset(const std::vector<double>& t,
                                                                 const std::vector<double>& T, double alpha,
                                                                 double T_ref, double tan_beta) {
  const size_t n = t.size();
  std::vector<double> rate(n), eta(n, 0.0), B(n);
  for (size_t i = 0; i < n; ++i) rate[i] = alpha * (T[i] - T_ref);
  double cum = 0.0;
  for (size_t i = 1; i < n; ++i) {
    cum += 0.5 * (rate[i] + rate[i - 1]) * (t[i] - t[i - 1]);
    eta[i] = cum;
  }
  for (size_t i = 0; i < n; ++i) B[i] = eta[i] / tan_beta;
  return {B, eta};
}

}  // namespace coast

// Port of projection/measures.py (__main__): preventive measures at Mangsang-Okgye in the first-loss framework
// (no sea-level rise, nourishment spread by alongshore diffusion, setback). Writes out/measures_mangsang.json.
#include <cstdio>
#include <array>
#include <functional>

#include <tbb/parallel_for.h>

#include "coast/projection/common.hpp"

using namespace coast;
using namespace coast::proj;

static std::string fy(double y) { return std::isnan(y) ? "nan" : repr(y); }
static const std::vector<std::string> KEYS = {"frac_2050", "frac_2100", "any_2050", "any_2100", "any_median_year", "n10_2100", "n50_2100"};

int main() {
  Vuln vu;
  const int N = vu.N;
  const std::vector<std::string> NAMES = {"calibrated", "rotation", "idealised"};
  for (auto& n : NAMES) vu.ens(n);
  std::map<std::string, double> D;
  const std::map<std::string, double> KAP = {{"calibrated", 469.0}, {"rotation", 1289.0}, {"idealised", 5000.0}};
  // a, c-, c+ of the three parameter sets (ensemble_meta.json)
  const std::map<std::string, std::array<double, 3>> PAR = {{"calibrated", {-0.0013390791900338276, -0.07785850730415425, -0.028061776045302952}},
                                                            {"rotation", {-0.0013390791900338276, -0.07785850730415425, -0.028061776045302952}},
                                                            {"idealised", {-0.009, -0.2, -0.13}}};
  for (auto& n : NAMES) D[n] = diffusivity(KAP.at(n));
  std::vector<char> zone(N), all(N, 1);
  int nz = 0;
  for (int i = 0; i < N; ++i) { zone[i] = vu.S[i] >= 150 && vu.S[i] <= 2000; nz += zone[i]; }
  const double ell = nz * 50.0, L = N * 50.0, H_ACTIVE = 10.0;
  std::printf("alongshore diffusivity [m2/yr]: {");
  for (size_t k = 0; k < NAMES.size(); ++k) std::printf("%s'%s': %.0f", k ? ", " : "", NAMES[k].c_str(), D[NAMES[k]]);
  std::printf("} | half-life of a %.0f m placement (0.21 l^2/D) [yr]: {", ell);
  for (size_t k = 0; k < NAMES.size(); ++k) std::printf("%s'%s': %.1f", k ? ", " : "", NAMES[k].c_str(), 0.21 * ell * ell / D[NAMES[k]]);
  std::printf("}\n");
  Json out = Json::object();
  Json dj = Json::object();
  for (auto& n : NAMES) dj[n] = Json(D[n]);
  out["diffusivity_m2_per_yr"] = dj;
  out["zone_m"] = Json(std::vector<int>{150, 2000});
  out["h_active"] = Json(H_ACTIVE);
  std::printf("\ncolumns: share of length lost by 2100 | P(any) 2050 | P(any) 2100 | median first year | transects with P >= 10 %% in 2100\n");

  struct Block { std::string name, sc; Json o; std::string log; };
  std::vector<Block> blocks;
  for (auto& n : NAMES)
    for (const char* sc : {"ssp245", "ssp585"}) blocks.push_back({n, sc, Json::object(), ""});

  tbb::parallel_for(size_t(0), blocks.size(), [&](size_t b) {
    auto& B = blocks[b];
    const auto& smin = vu.ens(B.name);
    const double Dn = D[B.name];
    char buf[512];
    auto row = [&](const std::string& lab, const std::string& key, LossOpt o) {
      o.scenario = B.sc;
      auto r = vu.summary(vu.first_loss(smin, o));
      std::snprintf(buf, sizeof buf, "%-58s %.3f | %.2f | %.2f | %s | n10 %lld\n", lab.c_str(), r.frac[2], r.any[0], r.any[2],
                    fy(r.any_median_year).c_str(), (long long)r.n10[2]);
      B.log += buf;
      B.o[key] = r.pick(KEYS);
    };
    B.log += "--- " + B.name + ", " + B.sc + "\n";
    row("no measure", "no measure", {});
    { LossOpt o; o.F = 0.0; row("reference: no sea-level rise", "no sea-level rise", o); }
    for (double X : {10.0, 20.0, 30.0}) {
      auto ex = nourishment(N, all, X, 2030, 0, Dn);
      LossOpt o; o.extra = &ex;
      std::snprintf(buf, sizeof buf, "whole beach +%.0f m once in 2030 (%.2f Mm3)", X, X * L * H_ACTIVE / 1e6);
      std::string lab = buf;
      std::snprintf(buf, sizeof buf, "whole beach +%.0f m in 2030", X);
      row(lab, buf, o);
    }
    for (double X : {20.0, 40.0}) {
      {
        auto ex = nourishment(N, zone, X, 2030, 0, Dn);
        LossOpt o; o.extra = &ex;
        std::snprintf(buf, sizeof buf, "NW stretch +%.0f m once in 2030 (%.2f Mm3)", X, X * ell * H_ACTIVE / 1e6);
        std::string lab = buf;
        std::snprintf(buf, sizeof buf, "NW stretch +%.0f m once", X);
        row(lab, buf, o);
      }
      {
        auto ex = nourishment(N, zone, X, 2030, 10, Dn);
        LossOpt o; o.extra = &ex;
        std::snprintf(buf, sizeof buf, "NW stretch +%.0f m every 10 yr from 2030 (8 x %.2f Mm3)", X, X * ell * H_ACTIVE / 1e6);
        std::string lab = buf;
        std::snprintf(buf, sizeof buf, "NW stretch +%.0f m every 10 yr", X);
        row(lab, buf, o);
      }
    }
    // sensitivity: the fill does not move the equilibrium and relaxes at the linearised cross-shore rate
    // a c sqrt(E) of the erosion (c-) or accretion (c+) branch
    for (const char* br : {"c-", "c+"}) {
      const double rate = xs_relax_rate(PAR.at(B.name)[0], br[1] == '-' ? PAR.at(B.name)[1] : PAR.at(B.name)[2]);
      B.o[std::string("relax rate ") + br + " [1/yr]"] = Json(rate);
      // mid-year evaluation (as the reference rows) and end-of-year evaluation (smallest fill within each year)
      for (const double when : {0.5, 1.0}) {
        const std::string tag = when == 0.5 ? "" : ", year end";
        {
          auto ex = nourishment(N, all, 10.0, 2030, 0, Dn, rate, when);
          LossOpt o; o.extra = &ex;
          row(std::string("whole beach +10 m once, relaxing (") + br + tag + ")", std::string("whole beach +10 m in 2030, relax ") + br + tag, o);
        }
        {
          auto ex = nourishment(N, zone, 20.0, 2030, 10, Dn, rate, when);
          LossOpt o; o.extra = &ex;
          row(std::string("NW stretch +20 m every 10 yr, relaxing (") + br + tag + ")", std::string("NW stretch +20 m every 10 yr, relax ") + br + tag, o);
        }
      }
    }
    for (double Wt : {60.0, 80.0, 100.0}) {
      // the setback line is established in 2030, like the other measures (width added from 2030 on)
      Nd<double> add({size_t(NYEARS), size_t(N)}, 0.0);
      int cnt = 0;
      std::vector<double> pos;
      for (int i = 0; i < N; ++i) {
        const double ad = std::max(0.0, Wt - vu.W0[i]) * double(vu.W0[i] > 0);
        for (int k = 0; k < NYEARS; ++k) if (Y0 + k >= 2030) add(k, i) = ad;
        if (ad > 0) { ++cnt; pos.push_back(ad); }
      }
      LossOpt o; o.extra = &add;
      std::snprintf(buf, sizeof buf, "setback: landward limit moved so that width >= %.0f m (%.1f km, mean %.0f m)", Wt, cnt * 0.05,
                    np_mean(pos));
      std::string lab = buf;
      std::snprintf(buf, sizeof buf, "setback to %.0f m", Wt);
      row(lab, buf, o);
    }
    auto worst = [&](const Nd<double>& ex) {
      LossOpt o; o.scenario = B.sc; o.extra = &ex;
      auto r = vu.summary(vu.first_loss(smin, o));
      double m = -HUGE_VAL;
      for (size_t j = 0; j < r.nv; ++j) m = std::max(m, r.P[(NYEARS - 1) * r.nv + j]);
      return m;
    };
    std::vector<std::pair<std::string, std::function<Nd<double>(double)>>> req = {
        {"whole beach once", [&](double X) { return nourishment(N, all, X, 2030, 0, Dn); }},
        {"NW stretch every 10 yr", [&](double X) { return nourishment(N, zone, X, 2030, 10, Dn); }}};
    for (auto& [lab, fn] : req) {
      double lo = 0.0, hi = 200.0;
      if (worst(fn(hi)) >= 0.10) {
        B.o["required " + lab] = Json();
        B.log += "required advance, " + lab + ": more than 200 m (not reachable this way)\n";
        continue;
      }
      for (int it = 0; it < 12; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (worst(fn(mid)) >= 0.10) lo = mid;
        else hi = mid;
      }
      B.o["required " + lab] = Json(hi);
      std::snprintf(buf, sizeof buf, "required advance, %s, for P < 10 %% at every transect until 2100: %.0f m\n", lab.c_str(), hi);
      B.log += buf;
    }
  });
  for (auto& B : blocks) {
    std::printf("%s", B.log.c_str());
    out[B.name + "|" + B.sc] = B.o;
  }
  save_json(out, outdir() + "/measures_mangsang.json", true);
}

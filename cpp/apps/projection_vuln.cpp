// Port of projection/vuln.py (__main__): first loss of the dry beach at Mangsang-Okgye for all scenarios, parameter
// sets, warming levels and the one-factor-at-a-time variations. Needs out/ens_*.npz and out/width_mangsang.json.
// Writes out/vuln_mangsang.npz and out/vuln_mangsang.json.
#include <cstdio>
#include <functional>

#include <tbb/parallel_for.h>

#include "coast/projection/common.hpp"

using namespace coast;
using namespace coast::proj;

static std::string fmt_year(double y) { return std::isnan(y) ? "nan" : repr(y); }

int main() {
  Vuln vu;
  const int N = vu.N;
  {
    std::vector<double> wv, sv;
    for (int i = 0; i < N; ++i)
      if (vu.valid[i]) { wv.push_back(vu.W0[i]); sv.push_back(vu.S[i]); }
    size_t im = std::min_element(wv.begin(), wv.end()) - wv.begin();
    std::printf("valid transects %zu of %d | width median %.0f, min %.0f (s = %.0f m)\n", wv.size(), N, np_median(wv),
                wv[im], sv[im]);
  }
  const std::vector<std::string> NAMES = {"calibrated", "rotation", "idealised"};
  for (auto& n : NAMES) vu.ens(n);

  struct Case {
    std::string key, label, name;
    LossOpt o;
    int kind;  // 0 scenario x set, 1 warming, 2 one at a time
    double T = 0;
  };
  std::vector<Case> cases;
  for (auto& sc : Climate::ssp())
    for (auto& n : NAMES) {
      Case c{sc + "|" + n + "|60|5", "", n, {}, 0};
      c.o.scenario = sc;
      cases.push_back(c);
    }
  for (auto& [T, sc] : Climate::warming()) {
    Case c{sc + "|calibrated|60|5", "", "calibrated", {}, 1, T};
    c.o.scenario = sc;
    cases.push_back(c);
  }
  std::vector<double> wm10(vu.W0), wp10(vu.W0);
  for (auto& x : wm10) x -= 10.0;
  for (auto& x : wp10) x += 10.0;
  auto oat = [&](const std::string& lab, std::function<void(Case&)> f) {
    Case c{"", lab, "calibrated", {}, 2};
    f(c);
    cases.push_back(c);
  };
  oat("baseline", [](Case&) {});
  oat("scenario ssp126", [](Case& c) { c.o.scenario = "ssp126"; });
  oat("scenario ssp585", [](Case& c) { c.o.scenario = "ssp585"; });
  oat("Bruun factor 40", [](Case& c) { c.o.F = 40.0; });
  oat("Bruun factor 80", [](Case& c) { c.o.F = 80.0; });
  oat("Bruun factor 100", [](Case& c) { c.o.F = 100.0; });
  oat("sea-level quantile 17 %", [](Case& c) { c.o.u = 0.17; });
  oat("sea-level quantile 83 %", [](Case& c) { c.o.u = 0.83; });
  oat("sea-level quantile 95 %", [](Case& c) { c.o.u = 0.95; });
  oat("parameters idealised", [](Case& c) { c.name = "idealised"; });
  oat("parameters rotation", [](Case& c) { c.name = "rotation"; });
  oat("no wave variability", [](Case& c) { c.o.waves = false; });
  oat("critical width 20 m", [](Case& c) { c.o.Wc = 20.0; });
  oat("width -10 m (measurement)", [&](Case& c) { c.o.w0 = &wm10; });
  oat("width +10 m (measurement)", [&](Case& c) { c.o.w0 = &wp10; });

  std::vector<Summary> res(cases.size());
  tbb::parallel_for(size_t(0), cases.size(), [&](size_t k) {
    res[k] = vu.summary(vu.first_loss(vu.ens(cases[k].name), cases[k].o));
  });

  Json cj = Json::object(), oj = Json::object();
  std::printf("\n== scenario x parameter set (F = 60, Wc = 5 m): share of length lost by 2050 / 2100 | P(any loss) 2050 / 2100 | transects with P>=50 %% in 2100 | median year of first loss anywhere\n");
  bool warm_hdr = false, oat_hdr = false;
  for (size_t k = 0; k < cases.size(); ++k) {
    const auto& c = cases[k];
    const auto& r = res[k];
    if (c.kind == 0) {
      cj[c.key] = r.scalars();
      std::printf("%-7s %-10s  %.3f / %.3f | %.2f / %.2f | %3lld | %s\n", c.o.scenario.c_str(), c.name.c_str(), r.frac[0],
                  r.frac[2], r.any[0], r.any[2], (long long)r.n50[2], fmt_year(r.any_median_year).c_str());
    } else if (c.kind == 1) {
      if (!warm_hdr) { std::printf("\n== warming level (calibrated, F = 60, Wc = 5)\n"); warm_hdr = true; }
      cj[c.key] = r.scalars();
      std::printf("%.1f K  rise 2100 %.2f m | %.3f / %.3f | %.2f / %.2f | %3lld | %s\n", c.T,
                  sea_level().rise("mukho", c.o.scenario, {2100.5}, {0.5})(0, 0), r.frac[0], r.frac[2], r.any[0], r.any[2],
                  (long long)r.n50[2], fmt_year(r.any_median_year).c_str());
    } else {
      if (!oat_hdr) {
        std::printf("\n== one factor at a time around ssp245, calibrated, F = 60, Wc = 5: share lost by 2100, P(any) 2100, median first year\n");
        oat_hdr = true;
      }
      oj[c.label] = r.pick({"frac_2050", "frac_2100", "any_2050", "any_2100", "any_median_year", "n10_2100", "n50_2100"});
      std::printf("%-28s %.3f | %.2f | %s | n10 %lld\n", c.label.c_str(), r.frac[2], r.any[2],
                  fmt_year(r.any_median_year).c_str(), (long long)r.n10[2]);
    }
  }
  // npz: s, W0, years, then P, t50, t10 of the scenario and warming cases
  Npz z;
  std::vector<double> sv, wv;
  for (int i = 0; i < N; ++i)
    if (vu.valid[i]) { sv.push_back(vu.S[i]); wv.push_back(vu.W0[i]); }
  z.add("s", sv);
  z.add("W0", wv);
  std::vector<int64_t> yrs;
  for (int y = Y0; y <= Y1; ++y) yrs.push_back(y);
  z.add("years", yrs);
  auto zkey = [](std::string k) {
    std::string o;
    for (char ch : k) o += ch == '|' ? std::string("__") : std::string(1, ch);
    return o;
  };
  for (const char* part : {"P", "t50", "t10"})
    for (size_t k = 0; k < cases.size(); ++k) {
      if (cases[k].kind == 2) continue;
      const auto& r = res[k];
      const std::string name = zkey(cases[k].key) + "__" + part;
      if (std::string(part) == "P") {
        std::vector<float> P(r.P.begin(), r.P.end());
        z.add(name, P, {size_t(NYEARS), r.nv});
      } else {
        z.add(name, std::string(part) == "t50" ? r.t50 : r.t10);
      }
    }
  z.save(outdir() + "/vuln_mangsang.npz");
  Json out = Json::object();
  out["cases"] = cj;
  out["one_at_a_time"] = oj;
  Json rj = Json::object();
  std::vector<std::string> scs = Climate::ssp();
  for (auto& [T, sc] : Climate::warming()) scs.push_back(sc);
  for (auto& sc : scs) {
    auto q = sea_level().rise("mukho", sc, {2100.5}, {0.05, 0.17, 0.5, 0.83, 0.95});
    Json a = Json::array();
    for (int i = 0; i < 5; ++i) a.push(Json(q(i, 0)));
    rj[sc] = a;
  }
  out["rise_2100"] = rj;
  save_json(out, outdir() + "/vuln_mangsang.json", true);
}

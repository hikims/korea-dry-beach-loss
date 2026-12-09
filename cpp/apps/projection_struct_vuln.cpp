// Port of projection/struct_vuln.py and projection/struct_vuln_matched.py: first loss at Mangsang-Okgye with the
// structure ensembles of projection_struct_mangsang.
//   projection_struct_vuln           -> out/struct_mangsang.json  (needs out/struct/{meta.json, *.npz})
//   projection_struct_vuln matched   -> out/struct_matched.json   (needs out/struct/{meta_matched.json, m_*.npz})
#include <cstdio>

#include "coast/projection/common.hpp"

using namespace coast;
using namespace coast::proj;

namespace {
const std::string OUT = outdir() + "/struct";
const std::vector<std::string> SETS = {"calibrated", "rotation", "idealised"};
const std::vector<std::string> KEYS = {"frac_2050", "frac_2100", "any_2050", "any_2100", "any_median_year", "n10_2100", "n50_2100"};
std::string fy(double y) { return std::isnan(y) ? "nan" : repr(y); }

struct Loaded {
  Nd<float> smin, mean;
};
Loaded load(const std::string& tag) {
  auto z = load_npz(OUT + "/" + tag + ".npz");
  auto s = Nd<int16_t>::from(z.at("smin"));
  Loaded l;
  l.smin = Nd<float>(s.shape);
  for (size_t k = 0; k < s.v.size(); ++k) l.smin.v[k] = float(s.v[k]) / 100.0f;
  l.mean = Nd<float>::from(z.at("mean"));
  return l;
}

struct Ctx {
  Vuln vu;
  std::vector<char> inz;
  explicit Ctx(const Json& meta) {
    auto zone = meta.at("zone").nums();
    inz.resize(vu.N);
    for (int i = 0; i < vu.N; ++i) inz[i] = vu.S[i] >= zone[0] && vu.S[i] <= zone[1];
  }
  struct Res {
    Json o;
    std::vector<double> P;
  };
  Res res(const Nd<int16_t>& first) const {
    auto r = vu.summary(first);
    Res out;
    out.o = r.pick(KEYS);
    out.P = r.last_row_full(vu.valid);
    std::vector<double> a, b;
    for (int i = 0; i < vu.N; ++i) (inz[i] ? a : b).push_back(out.P[i]);
    out.o["frac_zone_2100"] = Json(np_nanmean(a));
    out.o["frac_outside_2100"] = Json(np_nanmean(b));
    const size_t k = nanargmax(out.P);
    out.o["worst_P_2100"] = Json(out.P[k]);
    out.o["worst_s"] = Json(vu.S[k]);
    return out;
  }
  Res run(const Nd<float>& smin, const std::string& sc, double F = 60.0, const Nd<double>* extra = nullptr) const {
    LossOpt o;
    o.scenario = sc;
    o.F = F;
    o.extra = extra;
    return res(vu.first_loss(smin, o));
  }
};
Json plist(const std::vector<double>& P) { return Json(P); }
double D_of(const std::string& name) {
  static const std::map<std::string, double> K = {{"calibrated", 469.0}, {"rotation", 1289.0}, {"idealised", 5000.0}};
  return diffusivity(K.at(name));
}

void struct_vuln() {
  Json META = Json::load(OUT + "/meta.json");
  Ctx C(META);
  auto& vu = C.vu;
  auto zone = META.at("zone").nums();
  Json out = Json::object();
  out["part1"] = Json::object();
  out["part2"] = Json::object();
  out["P"] = Json::object();
  std::printf("== Part 1. share of length lost by 2100 (F = 60, Wc = 5): no structures -> with the two harbour breakwaters | P(any) | median first year\n");
  for (std::string sc : {"none", "ssp126", "ssp245", "ssp585"})
    for (auto& name : SETS) {
      const std::string scn = sc == "none" ? "ssp245" : sc;
      const double F = sc == "none" ? 0.0 : 60.0;
      auto r0 = C.run(vu.ens(name), scn, F);
      auto sm = load(name + "_existing");
      auto r1 = C.run(sm.smin, scn, F);
      Json p = Json::object();
      p["without"] = r0.o;
      p["existing"] = r1.o;
      out["part1"][sc + "|" + name] = p;
      out["P"][sc + "|" + name + "|without"] = plist(r0.P);
      out["P"][sc + "|" + name + "|existing"] = plist(r1.P);
      std::printf("%-7s %-10s %.3f -> %.3f | %.2f -> %.2f | %s -> %s | zone %.3f -> %.3f | worst s %.0f -> %.0f\n", sc.c_str(), name.c_str(),
                  r0.o.at("frac_2100").num(), r1.o.at("frac_2100").num(), r0.o.at("any_2100").num(), r1.o.at("any_2100").num(),
                  fy(r0.o.at("any_median_year").num()).c_str(), fy(r1.o.at("any_median_year").num()).c_str(),
                  r0.o.at("frac_zone_2100").num(), r1.o.at("frac_zone_2100").num(), r0.o.at("worst_s").num(), r1.o.at("worst_s").num());
    }
  std::printf("\n== Part 2. measures built in %lld on s = %.0f-%.0f m. Columns: share lost by 2100 (all | inside the stretch | outside) | P(any) 2100 | median first year | worst transect\n",
              (long long)META.at("build").integer(), zone[0], zone[1]);
  auto line = [](const std::string& lab, const Json& r) {
    std::printf("%-22s %.3f | %.3f | %.3f | %.2f | %s | P %.2f at s %.0f\n", lab.c_str(), r.at("frac_2100").num(), r.at("frac_zone_2100").num(),
                r.at("frac_outside_2100").num(), r.at("any_2100").num(), fy(r.at("any_median_year").num()).c_str(), r.at("worst_P_2100").num(),
                r.at("worst_s").num());
  };
  for (auto& name : SETS)
    for (std::string sc : {"ssp245", "ssp585"}) {
      std::printf("--- %s, %s\n", name.c_str(), sc.c_str());
      auto sm = load(name + "_existing");
      auto r = C.run(sm.smin, sc);
      out["part2"][name + "|" + sc + "|none"] = r.o;
      out["P"][sc + "|" + name + "|none"] = plist(r.P);
      line("no measure", r.o);
      for (auto& mk : META.at("measures").items())
        for (std::string var : {"mp", "full"}) {
          auto s2 = load(name + "_" + mk.first + "_" + var);
          auto q = C.run(s2.smin, sc);
          out["part2"][name + "|" + sc + "|" + mk.first + "|" + var] = q.o;
          out["P"][sc + "|" + name + "|" + mk.first + "|" + var] = plist(q.P);
          line(mk.first + " (" + var + ")", q.o);
        }
    }
  save_json(out, outdir() + "/struct_mangsang.json", true);
  std::printf("\n== Part 3. detached breakwaters, calibrated, mean-preserving: share lost by 2100 (all | stretch | outside), SSP2-4.5 then SSP5-8.5; salient = largest mean advance in 2100\n");
  std::map<double, Loaded> ex;
  ex[0.5] = load("calibrated_existing");
  ex[0.0] = load("x_calibrated_existing_k2k1_0");
  ex[1.0] = load("x_calibrated_existing_k2k1_1");
  struct Row { std::string lab, tag; double kk; };
  std::vector<Row> rows = {{"baseline layout and closures", "calibrated_detached_mp", 0.5},
                           {"no wave-height-gradient transport (K2/K1 = 0)", "x_calibrated_k2k1_0", 0.0},
                           {"K2/K1 = 1", "x_calibrated_k2k1_1", 1.0},
                           {"100 m offshore", "x_calibrated_x100", 0.5},
                           {"250 m offshore", "x_calibrated_x250", 0.5},
                           {"segments 300 m, gaps 100 m", "x_calibrated_long", 0.5},
                           {"along the whole beach (14 segments)", "x_calibrated_wholebeach", 0.5}};
  Json sens = Json::object();
  const size_t N = vu.N, Y = NYEARS;
  for (auto& rw : rows) {
    auto sm = load(rw.tag);
    std::vector<float> d(N);
    for (size_t i = 0; i < N; ++i) d[i] = sm.mean(Y - 1, i) - ex[rw.kk].mean(Y - 1, i);
    Json o = Json::object();
    for (std::string sc : {"ssp245", "ssp585"}) {
      auto r0 = C.run(ex[rw.kk].smin, sc);
      auto r = C.run(sm.smin, sc);
      Json q = Json::object();
      q["none"] = r0.o.at("frac_2100");
      q["frac"] = r.o.at("frac_2100");
      q["zone"] = r.o.at("frac_zone_2100");
      q["outside"] = r.o.at("frac_outside_2100");
      o[sc] = q;
    }
    const float dmax = *std::max_element(d.begin(), d.end()), dmin = *std::min_element(d.begin(), d.end());
    o["salient_max"] = Json(double(dmax));
    o["retreat_max"] = Json(double(dmin));
    sens[rw.lab] = o;
    std::printf("%-46s none %.3f -> %.3f | %.3f | %.3f || none %.3f -> %.3f | %.3f | %.3f || salient %+.1f, largest retreat %+.1f m\n", rw.lab.c_str(),
                o.at("ssp245").at("none").num(), o.at("ssp245").at("frac").num(), o.at("ssp245").at("zone").num(), o.at("ssp245").at("outside").num(),
                o.at("ssp585").at("none").num(), o.at("ssp585").at("frac").num(), o.at("ssp585").at("zone").num(), o.at("ssp585").at("outside").num(),
                dmax, dmin);
  }
  out["part3"] = sens;
  std::printf("\n== Part 4. structure and nourishment together (nourishment added as in measures.py; the structure does not hold the fill in this sum)\n");
  Json comb = Json::object();
  std::vector<char> zn(N);
  for (size_t i = 0; i < N; ++i) zn[i] = vu.S[i] >= zone[0] && vu.S[i] <= zone[1];
  for (auto& name : SETS) {
    const double D = D_of(name);
    for (std::string sc : {"ssp245", "ssp585"}) {
      auto sm0 = load(name + "_existing"), sm1 = load(name + "_detached_mp");
      Json o = Json::object();
      struct R { std::string lab; const Nd<float>* s; double X; int ev; };
      std::vector<R> rr = {{"no measure", &sm0.smin, 0.0, 0}, {"detached breakwaters", &sm1.smin, 0.0, 0},
                           {"nourishment +20 m once", &sm0.smin, 20.0, 0}, {"detached + 20 m once", &sm1.smin, 20.0, 0},
                           {"nourishment +20 m every 10 yr", &sm0.smin, 20.0, 10}, {"detached + 20 m every 10 yr", &sm1.smin, 20.0, 10},
                           {"nourishment +10 m every 10 yr", &sm0.smin, 10.0, 10}, {"detached + 10 m every 10 yr", &sm1.smin, 10.0, 10}};
      std::printf("%-10s %s: ", name.c_str(), sc.c_str());
      for (size_t k = 0; k < rr.size(); ++k) {
        Nd<double> ex2;
        if (rr[k].X > 0) ex2 = nourishment(int(N), zn, rr[k].X, 2030, rr[k].ev, D);
        auto r = C.run(*rr[k].s, sc, 60.0, rr[k].X > 0 ? &ex2 : nullptr);
        o[rr[k].lab] = r.o;
        std::printf("%s%s %.3f", k ? " | " : "", rr[k].lab.c_str(), r.o.at("frac_2100").num());
      }
      std::printf("\n");
      comb[name + "|" + sc] = o;
    }
  }
  out["part4"] = comb;
  save_json(out, outdir() + "/struct_mangsang.json", true);
}

void struct_vuln_matched() {
  Json META = Json::load(OUT + "/meta.json");
  Ctx C(META);
  auto& vu = C.vu;
  auto zone = META.at("zone").nums();
  Json OLD = Json::load(outdir() + "/struct_mangsang.json");
  Json out = Json::object();
  out["part1"] = Json::object();
  out["part2"] = Json::object();
  out["P"] = Json::object();
  out["meta"] = Json::load(OUT + "/meta_matched.json");
  struct M3 { std::string mk, lab, old; };
  std::vector<M3> MEAS = {{"detached", "detached breakwaters (Kt 0)", "detached"}, {"submerged06", "submerged, Kt 0.6", "submerged"},
                          {"submerged", "submerged, Kt 0.8", ""}, {"reef", "submerged long segments, Kt 0.8", ""},
                          {"groynes", "groynes 100 m", "groynes"}, {"groynes200", "groynes 200 m", "groynes200"}};
  const size_t N = vu.N, Y = NYEARS;
  std::printf("== share of length lost by 2100 [%%]: closures of section 4 (K2/K1 0.5, Kt 0.6) -> matched (K2/K1 1, Kt 0.8) | inside the stretch | outside | largest advance in 2100\n");
  for (auto& name : SETS)
    for (std::string sc : {"ssp245", "ssp585"}) {
      std::printf("--- %s, %s\n", name.c_str(), sc.c_str());
      auto sm0 = load("m_" + name + "_existing");
      auto r0 = C.run(sm0.smin, sc);
      out["part1"][name + "|" + sc + "|none"] = r0.o;
      out["P"][sc + "|" + name + "|none"] = plist(r0.P);
      std::printf("%-34s %5.1f -> %5.1f | %5.1f | %5.1f\n", "no measure", 100 * OLD.at("part2").at(name + "|" + sc + "|none").at("frac_2100").num(),
                  100 * r0.o.at("frac_2100").num(), 100 * r0.o.at("frac_zone_2100").num(), 100 * r0.o.at("frac_outside_2100").num());
      for (auto& m : MEAS) {
        auto sm = load("m_" + name + "_" + m.mk);
        auto r = C.run(sm.smin, sc);
        float amax = -INFINITY;
        for (size_t i = 0; i < N; ++i) amax = std::max(amax, float(sm.mean(Y - 1, i) - sm0.mean(Y - 1, i)));
        r.o["advance_max"] = Json(double(amax));
        out["part1"][name + "|" + sc + "|" + m.mk] = r.o;
        out["P"][sc + "|" + name + "|" + m.mk] = plist(r.P);
        char old[16] = "    -";
        if (!m.old.empty()) std::snprintf(old, sizeof old, "%5.1f", 100 * OLD.at("part2").at(name + "|" + sc + "|" + m.old + "|mp").at("frac_2100").num());
        std::printf("%-34s %s -> %5.1f | %5.1f | %5.1f | %+5.1f m\n", m.lab.c_str(), old, 100 * r.o.at("frac_2100").num(),
                    100 * r.o.at("frac_zone_2100").num(), 100 * r.o.at("frac_outside_2100").num(), double(amax));
      }
    }
  std::printf("\n== with nourishment (added as in measures.py; the structure does not hold the fill in this sum) [%%]\n");
  std::vector<char> zn(N);
  for (size_t i = 0; i < N; ++i) zn[i] = vu.S[i] >= zone[0] && vu.S[i] <= zone[1];
  for (auto& name : SETS) {
    const double D = D_of(name);
    for (std::string sc : {"ssp245", "ssp585"}) {
      auto sm0 = load("m_" + name + "_existing"), smd = load("m_" + name + "_detached"), sms = load("m_" + name + "_submerged");
      struct R { std::string lab; const Nd<float>* s; double X; int ev; };
      std::vector<R> rr = {{"no measure", &sm0.smin, 0.0, 0}, {"detached", &smd.smin, 0.0, 0}, {"submerged", &sms.smin, 0.0, 0},
                           {"20 m once", &sm0.smin, 20.0, 0}, {"detached + 20 m once", &smd.smin, 20.0, 0}, {"submerged + 20 m once", &sms.smin, 20.0, 0},
                           {"10 m every 10 yr", &sm0.smin, 10.0, 10}, {"detached + 10 m every 10 yr", &smd.smin, 10.0, 10},
                           {"submerged + 10 m every 10 yr", &sms.smin, 10.0, 10}, {"20 m every 10 yr", &sm0.smin, 20.0, 10}};
      Json o = Json::object();
      std::printf("%-10s %s: ", name.c_str(), sc.c_str());
      for (size_t k = 0; k < rr.size(); ++k) {
        Nd<double> ex2;
        if (rr[k].X > 0) ex2 = nourishment(int(N), zn, rr[k].X, 2030, rr[k].ev, D);
        auto r = C.run(*rr[k].s, sc, 60.0, rr[k].X > 0 ? &ex2 : nullptr);
        o[rr[k].lab] = r.o;
        std::printf("%s%s %.1f", k ? " | " : "", rr[k].lab.c_str(), 100 * r.o.at("frac_2100").num());
      }
      std::printf("\n");
      out["part2"][name + "|" + sc] = o;
    }
  }
  save_json(out, outdir() + "/struct_matched.json", true);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "matched") struct_vuln_matched();
  else struct_vuln();
}

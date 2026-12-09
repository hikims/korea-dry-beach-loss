// Data behind the figure scripts of projection/ (the numerical parts of make_figures_proj.py and make_figures_reg.py).
//   projection_figdata [proj|reg|coast|all]   (default all)
// proj  -> out/figdata_proj.npz   p01 sea-level fan (Mukho, ssp585/245/126, quantiles .17/.5/.83, 2021-2100),
//                                 p02 sea level in 2100 against the warming level (5 quantiles),
//                                 p04 probability of loss by 2100 (calibrated, SSP2-4.5), p05 P of calibrated SSP5-8.5,
//          out/figures_proj.json  p06 share of the length lost by 2100 for three parameter sets x warming levels
//          (needs out/ens_*.npz and out/width_mangsang.json)
// reg   -> out/reg_ranking.csv, out/reg_summary.json, out/figdata_reg.json (beaches in the order of the ranking,
//          inland ones left out), from out/reg_vuln.json
// coast -> out/figdata_coast.json: OSM coastline ways of data/osm/coastline_east.json merged into lines
//          (shapely.ops.linemerge), longest first, for the land of the r01 map
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <numeric>
#include <set>

#include <tbb/parallel_for.h>

#include "coast/npy.hpp"
#include "coast/projection/common.hpp"
#include "coast/projection/structures.hpp"

using namespace coast;
using namespace coast::proj;

// ====================================================================== proj
static void proj_data() {
  auto t0 = std::chrono::steady_clock::now();
  Npz z;
  // p01
  std::vector<double> yr;
  for (int y = 2021; y <= 2100; ++y) yr.push_back(y);
  std::vector<int64_t> yri(yr.begin(), yr.end());
  z.add("p01_years", yri);
  for (const char* sc : {"ssp585", "ssp245", "ssp126"}) {
    auto q = sea_level().rise("mukho", sc, yr, {0.17, 0.5, 0.83});
    z.add(std::string("p01_") + sc, q.v, {3, yr.size()});
  }
  // p02
  std::vector<double> T, q2;
  for (auto& [T_, sc] : Climate::warming()) {
    T.push_back(T_);
    auto q = sea_level().rise("mukho", sc, {2100.0}, {0.05, 0.17, 0.5, 0.83, 0.95});
    for (int i = 0; i < 5; ++i) q2.push_back(q(i, 0));
  }
  z.add("p02_T", T);
  z.add("p02_q", q2, {T.size(), 5});

  // p04, p05, p06
  Vuln vu;
  struct Case {
    std::string name, sc;
  };
  std::vector<Case> cases = {{"calibrated", "ssp245"}, {"calibrated", "ssp585"}};
  const std::vector<std::string> NAMES = {"calibrated", "rotation", "idealised"};
  for (auto& n : NAMES)
    for (auto& [T_, sc] : Climate::warming()) cases.push_back({n, sc});
  for (auto& n : NAMES) vu.ens(n);
  std::vector<Summary> res(cases.size());
  tbb::parallel_for(size_t(0), cases.size(), [&](size_t k) {
    LossOpt o;
    o.scenario = cases[k].sc;
    res[k] = vu.summary(vu.first_loss(vu.ens(cases[k].name), o));
  });
  const size_t nv = res[0].nv;
  std::vector<double> p04(res[0].P.end() - nv, res[0].P.end());
  z.add("p04_P", p04);
  z.add("p05_P", res[1].P, {size_t(NYEARS), nv});
  std::vector<int64_t> years;
  for (int y = Y0; y <= Y1; ++y) years.push_back(y);
  z.add("years", years);
  z.save(outdir() + "/figdata_proj.npz");

  Json p06 = Json::object();
  size_t k = 2;
  for (auto& n : NAMES) {
    Json a = Json::array();
    for (size_t i = 0; i < Climate::warming().size(); ++i, ++k) a.push(Json(100 * res[k].get("frac_2100")));
    p06[n] = a;
  }
  Json out = Json::object();
  out["p06"] = p06;
  save_json(out, outdir() + "/figures_proj.json", true);
  std::printf("proj: figdata_proj.npz, figures_proj.json (%.1f s)\n",
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

// ====================================================================== reg
static double tot(const std::vector<double>& a, const std::vector<double>& Lb) {
  std::vector<double> p(a.size());
  for (size_t i = 0; i < a.size(); ++i) p[i] = a[i] * Lb[i];
  return np_sum(p) / np_sum(Lb);
}

static std::vector<double> rankdata(const std::vector<double>& a) {  // scipy.stats.rankdata(method="average")
  const size_t n = a.size();
  std::vector<size_t> o(n);
  std::iota(o.begin(), o.end(), 0);
  std::stable_sort(o.begin(), o.end(), [&](size_t i, size_t j) { return a[i] < a[j]; });
  std::vector<double> r(n);
  for (size_t i = 0; i < n;) {
    size_t j = i;
    while (j + 1 < n && a[o[j + 1]] == a[o[i]]) ++j;
    const double rk = 0.5 * (double(i + 1) + double(j + 1));  // 0.5 * (count[d] + count[d-1] + 1)
    for (size_t m = i; m <= j; ++m) r[o[m]] = rk;
    i = j + 1;
  }
  return r;
}

static double spearman(const std::vector<double>& a, const std::vector<double>& b) {
  // np.corrcoef of the average ranks (column-stacked: means accumulate sequentially)
  auto ra = rankdata(a), rb = rankdata(b);
  const size_t n = a.size();
  double ma = 0, mb = 0;
  for (size_t i = 0; i < n; ++i) { ma += ra[i]; mb += rb[i]; }
  ma /= double(n);
  mb /= double(n);
  double saa = 0, sbb = 0, sab = 0;
  for (size_t i = 0; i < n; ++i) {
    const double x = ra[i] - ma, y = rb[i] - mb;
    saa += x * x;
    sbb += y * y;
    sab += x * y;
  }
  const double f = 1.0 / double(n - 1);
  double c = sab * f;
  c /= std::sqrt(saa * f);
  c /= std::sqrt(sbb * f);
  return std::clamp(c, -1.0, 1.0);
}

static std::string csv_field(const std::string& s) {  // csv.writer, QUOTE_MINIMAL
  if (s.find_first_of(",\"\r\n") == std::string::npos) return s;
  std::string o = "\"";
  for (char c : s) o += c == '"' ? std::string("\"\"") : std::string(1, c);
  return o + "\"";
}
static std::string pyint_round(double x) { return std::to_string((long long)std::nearbyint(x)); }
static std::string r3(double x) { return py_repr(pyround(x, 3)); }

static void reg() {
  const Json J = Json::load(outdir() + "/reg_vuln.json");
  const std::vector<double> CLAT = {35.2, 35.5, 35.8, 36.1, 36.5, 37.0, 37.5, 37.75, 38.2, 38.6};
  const std::vector<double> CLON = {129.22, 129.40, 129.50, 129.40, 129.44, 129.41, 129.12, 128.95, 128.59, 128.36};
  std::vector<const Json*> ALL, V;
  for (auto& v : J.elems())
    if (!v.has("skip")) ALL.push_back(&v);
  std::printf("left out as inland: [");
  bool first = true;
  for (auto* v : ALL) {
    if (v->at("lon").num() > np_interp(v->at("lat").num(), CLAT, CLON) - 0.12) {
      V.push_back(v);
    } else {
      std::printf("%s('%s', %s, %s)", first ? "" : ", ", v->at("id").str().c_str(), py_repr(v->at("lat").num()).c_str(),
                  py_repr(v->at("lon").num()).c_str());
      first = false;
    }
  }
  std::printf("]\n");
  const std::string key = "ssp245|calibrated";
  auto R = [](const Json* v, const std::string& k) -> const Json& { return v->at("res").at(k); };
  auto label = [](const Json* v) {
    const std::string& n = v->at("name").str();
    if (n.empty()) return std::string("이름 없음");
    return n.substr(0, n.find(" ("));
  };
  std::stable_sort(V.begin(), V.end(), [&](const Json* a, const Json* b) {
    return -R(a, key).at("share_2100").num() < -R(b, key).at("share_2100").num();
  });

  {
    std::ofstream f(outdir() + "/reg_ranking.csv", std::ios::binary);
    f << "\xEF\xBB\xBF";
    f << "rank,id,name,lat,lon,length_m,width_median_m,width_min_m,tide_gauge,share_lost_2050_ssp245,share_lost_2100_ssp126,"
         "share_lost_2100_ssp245,share_lost_2100_ssp585,share_lost_2100_ssp245_strong_response,share_lost_2100_no_rise,"
         "year_10pct_ssp245,year_10pct_ssp585,share_lost_2100_ssp245_common_sea_level,width_source\r\n";
    auto yr = [](const Json& x) { return x.is_null() ? std::string() : py_repr(x.num()); };
    for (size_t k = 0; k < V.size(); ++k) {
      const Json* v = V[k];
      std::vector<std::string> row = {
          std::to_string(k + 1), v->at("id").str(), v->at("name").str(), py_repr(v->at("lat").num()), py_repr(v->at("lon").num()),
          std::to_string((long long)v->at("length").num()), pyint_round(v->at("width_median").num()),
          pyint_round(v->at("width_min").num()), v->at("station").str(), r3(R(v, key).at("share_2050").num()),
          r3(R(v, "ssp126|calibrated").at("share_2100").num()), r3(R(v, key).at("share_2100").num()),
          r3(R(v, "ssp585|calibrated").at("share_2100").num()), r3(R(v, "ssp245|idealised").at("share_2100").num()),
          r3(R(v, "none|calibrated").at("share_2100").num()), yr(R(v, key).at("year_10")),
          yr(R(v, "ssp585|calibrated").at("year_10")), r3(R(v, "ssp245mukho|calibrated").at("share_2100").num()),
          v->at("width_source").str()};
      for (size_t c = 0; c < row.size(); ++c) f << (c ? "," : "") << csv_field(row[c]);
      f << "\r\n";
    }
  }

  const size_t n = V.size();
  auto F = [&](const std::string& k) {
    std::vector<double> a(n);
    for (size_t i = 0; i < n; ++i) a[i] = R(V[i], k).at("share_2100").num();
    return a;
  };
  std::vector<double> Lb(n), wp10(n), s2050(n);
  std::vector<std::string> st(n);
  for (size_t i = 0; i < n; ++i) {
    // weight: length of the transects that enter the share (those narrower than 10 m today are excluded from it)
    Lb[i] = V[i]->at("length").num() * (1.0 - V[i]->at("share_narrow_now").num());
    wp10[i] = V[i]->at("width_p10").num();
    s2050[i] = R(V[i], key).at("share_2050").num();
    st[i] = V[i]->at("station").str();
  }
  const auto sh = F(key);
  Json S = Json::object();
  S["n"] = Json((long long)n);
  {
    double Lfull = 0.0;
    for (auto* v : V) Lfull += v->at("length").num();
    S["length_km"] = Json(Lfull / 1000);
  }
  S["length_eligible_km"] = Json(np_sum(Lb) / 1000);
  Json w = Json::object();
  for (const char* k : {"ssp126|calibrated", "ssp245|calibrated", "ssp585|calibrated", "ssp245|idealised", "ssp585|idealised",
                        "none|calibrated", "none|idealised", "ssp245mukho|calibrated"})
    w[k] = Json(tot(F(k), Lb));
  S["weighted"] = w;
  S["weighted_2050_ssp245"] = Json(tot(s2050, Lb));
  auto count_ge = [&](const std::vector<double>& a) {
    Json o = Json::object();
    for (auto [q, s] : {std::pair{0.1, "0.1"}, {0.25, "0.25"}, {0.5, "0.5"}}) {
      long long c = 0;
      for (double x : a) c += x >= q;
      o[s] = Json(c);
    }
    return o;
  };
  S["n_share_ge"] = count_ge(sh);
  S["n_share_ge_ssp585"] = count_ge(F("ssp585|calibrated"));
  {
    long long c = 0;
    for (double x : F("none|calibrated")) c += x >= 0.1;
    S["n_norise_ge_10"] = Json(c);
  }
  S["rank_corr_common_sea_level"] = Json(spearman(sh, F("ssp245mukho|calibrated")));
  S["rank_corr_strong"] = Json(spearman(sh, F("ssp245|idealised")));
  S["rank_corr_width_p10"] = Json(spearman(sh, wp10));
  {
    std::vector<double> a, b, wi, wm;
    for (auto* v : V)
      if (v->at("res").has("ssp245map|calibrated")) {
        a.push_back(R(v, key).at("share_2100").num());
        b.push_back(R(v, "ssp245map|calibrated").at("share_2100").num());
        wi.push_back(v->at("width_median").num());
        wm.push_back(v->at("width_map_median").num());
      }
    Json m = Json::object();
    m["n"] = Json((long long)a.size());
    m["share_image"] = Json(np_sum(a) / double(a.size()));
    m["share_map"] = Json(np_sum(b) / double(b.size()));
    m["rank_corr"] = Json(spearman(a, b));
    m["width_image_median"] = Json(np_median(wi));
    m["width_map_median"] = Json(np_median(wm));
    S["map_width"] = m;
  }
  {
    const auto cm = F("ssp245mukho|calibrated");
    Json g = Json::object();
    for (const char* s_ : {"sokcho", "mukho", "pohang", "ulsan", "busan"}) {
      std::vector<double> L, a, c;
      for (size_t i = 0; i < n; ++i)
        if (st[i] == s_) {
          L.push_back(Lb[i]);
          a.push_back(sh[i] * Lb[i]);
          c.push_back(cm[i] * Lb[i]);
        }
      if (L.empty()) continue;
      Json o = Json::object();
      o["n"] = Json((long long)L.size());
      o["km"] = Json(np_sum(L) / 1000);
      o["ssp245"] = Json(np_sum(a) / np_sum(L));
      o["common"] = Json(np_sum(c) / np_sum(L));
      g[s_] = o;
    }
    S["by_gauge"] = g;
  }
  {
    const auto nr = F("none|calibrated");
    std::vector<size_t> o(n);
    std::iota(o.begin(), o.end(), 0);
    std::vector<double> att(n);
    for (size_t i = 0; i < n; ++i) att[i] = sh[i] - nr[i];
    std::stable_sort(o.begin(), o.end(), [&](size_t i, size_t j) { return -att[i] < -att[j]; });
    Json t = Json::array();
    for (size_t k = 0; k < std::min<size_t>(12, n); ++k) {
      Json r = Json::array();
      r.push(Json(label(V[o[k]])));
      r.push(Json(V[o[k]]->at("lat").num()));
      r.push(Json(pyround(att[o[k]], 3)));
      t.push(r);
    }
    S["top_attributable"] = t;
  }
  save_json(S, outdir() + "/reg_summary.json", false);
  std::printf("%s\n", S.dump(-1).c_str());

  // beaches in the order of the ranking with the label of the figures
  Json B = Json::array();
  for (auto* v : V) {
    Json b = *v;
    b["label"] = Json(label(v));
    B.push(b);
  }
  save_json(B, outdir() + "/figdata_reg.json", false);
  std::printf("beaches %zu | top 10: [", n);
  for (size_t k = 0; k < std::min<size_t>(10, n); ++k)
    std::printf("%s('%s', %s)", k ? ", " : "", label(V[k]).c_str(), py_repr(pyround(sh[k], 2)).c_str());
  std::printf("]\n");
}

// ====================================================================== coast
static void coast_lines() {
  const Json J = Json::load(pdir() + "/data/osm/coastline_east.json");
  using P = std::pair<double, double>;
  std::vector<std::vector<P>> ways;
  for (auto& w : J.at("elements").elems()) {
    if (w.at("type").str() != "way" || !w.has("geometry")) continue;
    std::vector<P> g;
    for (auto& q : w.at("geometry").elems()) g.push_back({q.at("lon").num(), q.at("lat").num()});
    ways.push_back(std::move(g));
  }
  // nodes of degree 2 join two lines (direction does not matter), as GEOS LineMerger
  std::map<P, std::vector<std::pair<size_t, int>>> ends;  // node -> (way, 0 start / 1 end)
  for (size_t i = 0; i < ways.size(); ++i) {
    ends[ways[i].front()].push_back({i, 0});
    ends[ways[i].back()].push_back({i, 1});
  }
  std::vector<char> used(ways.size(), 0);
  std::vector<std::vector<P>> lines;
  auto walk = [&](size_t w0, int from_end) {  // start at way w0, entering at its end `from_end`
    std::vector<P> line;
    size_t w = w0;
    int e = from_end;
    while (true) {
      used[w] = 1;
      std::vector<P> g = ways[w];
      if (e == 1) std::reverse(g.begin(), g.end());
      if (!line.empty()) g.erase(g.begin());
      line.insert(line.end(), g.begin(), g.end());
      const auto& nb = ends[line.back()];
      if (nb.size() != 2) break;
      auto nx = nb[0].first == w && nb[0].second == (e == 0 ? 1 : 0) ? nb[1] : nb[0];
      if (used[nx.first]) break;
      w = nx.first;
      e = nx.second;
    }
    return line;
  };
  for (auto& [p, nb] : ends)  // open lines start at nodes that are not of degree 2
    if (nb.size() != 2)
      for (auto [w, e] : nb)
        if (!used[w]) lines.push_back(walk(w, e));
  for (size_t i = 0; i < ways.size(); ++i)
    if (!used[i]) lines.push_back(walk(i, 0));
  auto len = [](const std::vector<P>& l) {
    double s = 0;
    for (size_t i = 1; i < l.size(); ++i) s += std::hypot(l[i].first - l[i - 1].first, l[i].second - l[i - 1].second);
    return s;
  };
  std::stable_sort(lines.begin(), lines.end(), [&](auto& a, auto& b) { return len(a) > len(b); });
  Json out = Json::array();
  for (auto& l : lines) {
    Json a = Json::array();
    for (auto& [x, y] : l) {
      Json q = Json::array();
      q.push(Json(x));
      q.push(Json(y));
      a.push(q);
    }
    out.push(a);
  }
  Json o = Json::object();
  o["lines"] = out;
  o.save(outdir() + "/figdata_coast.json", -1);
  std::printf("coast: %zu ways -> %zu lines\n", ways.size(), lines.size());
}

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "all";
  if (mode == "proj" || mode == "all") proj_data();
  if (mode == "reg" || mode == "all") reg();
  if (mode == "coast" || mode == "all") coast_lines();
  return 0;
}

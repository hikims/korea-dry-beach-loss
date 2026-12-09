// Port of projection/reg_vuln.py: first loss of the dry beach for every East Coast beach of out/reg_geometry.json
// (wave-year re-ordering ensemble per beach, two parameter sets, AR6 sea level of the nearest tide gauge).
// Writes out/reg_vuln.json.   usage: projection_reg_vuln [beach ids...]  (with ids: print only, as the Python)
#include <chrono>
#include <cstdio>
#include <filesystem>

#include <tbb/parallel_for.h>

#include "coast/projection/common.hpp"

using namespace coast;
using namespace coast::proj;

namespace {
constexpr size_t M = 200;
constexpr double F = 60.0, WC = 5.0, WMIN = 10.0;
const std::vector<ParamSet> SETS = {
    {"calibrated", -0.0013390791900338276, -0.07785850730415425, -0.028061776045302952, 468.98189551726523},
    {"idealised", -0.009, -0.2, -0.13, 5000.0}};

std::string station(double lat) {
  std::string best;
  double bd = HUGE_VAL;
  for (const char* s : {"sokcho", "mukho", "pohang", "ulsan", "busan"}) {
    const double d = std::abs(Climate::station_lat(s) - lat);
    if (d < bd) { bd = d; best = s; }
  }
  return best;
}

// first lost year per member and transect; B (M, years) or null for no rise
std::vector<int> first_loss(const Nd<float>& smin, const std::vector<double>& W0, const Nd<double>* B) {
  const size_t Mm = smin.dim(0), Y = smin.dim(1), n = smin.dim(2);
  std::vector<int> f(Mm * n);
  for (size_t m = 0; m < Mm; ++m)
    for (size_t i = 0; i < n; ++i) {
      int k0 = int(Y);
      for (size_t k = 0; k < Y; ++k) {
        double w = W0[i] + double(smin(m, k, i));
        w = w - (B ? (*B)(m, k) : 0.0);
        w = w + 0.0;
        if (w < WC) { k0 = int(k); break; }
      }
      f[m * n + i] = k0;
    }
  return f;
}

Json stats(const std::vector<int>& first, size_t Mm, size_t n) {
  std::vector<double> P(size_t(NYEARS) * n, 0.0), share(NYEARS);
  for (size_t m = 0; m < Mm; ++m)
    for (size_t i = 0; i < n; ++i)
      for (int k = first[m * n + i]; k < NYEARS; ++k) P[k * n + i] += 1.0;
  for (auto& x : P) x /= double(Mm);
  for (int k = 0; k < NYEARS; ++k) share[k] = pairwise_sum(&P[k * n], n) / double(n);
  auto yr = [&](double q) -> Json {
    if (!(share[NYEARS - 1] >= q)) return Json();
    for (int k = 0; k < NYEARS; ++k)
      if (share[k] >= q) return Json(double(Y0 + k));
    return Json();
  };
  long long np50 = 0;
  for (size_t i = 0; i < n; ++i) np50 += P[(NYEARS - 1) * n + i] >= 0.5;
  Json o = Json::object();
  o["share_2050"] = Json(share[2050 - Y0]);
  o["share_2070"] = Json(share[2070 - Y0]);
  o["share_2100"] = Json(share[NYEARS - 1]);
  o["year_10"] = yr(0.10);
  o["year_50"] = yr(0.50);
  o["n_p50_2100"] = Json(np50);
  return o;
}

struct Beach {
  Json r;
  std::string wfile;
  ModelForcing f;
  double delta = 0;
  WaveYears wy;
  Nd<int64_t> order;
  std::vector<double> u;
  Json out;
  bool skip = false;
};
}  // namespace

int main(int argc, char** argv) {
  auto t0 = std::chrono::steady_clock::now();
  std::vector<std::string> only(argv + 1, argv + argc);
  // wave points: data/waves/era5_<lat>_<lon>.csv, sorted
  std::vector<std::string> waves;
  for (auto& e : std::filesystem::directory_iterator(pdir() + "/data/waves")) {
    const std::string nm = e.path().filename().string();
    if (nm.rfind("era5_", 0) == 0 && nm.size() > 4 && nm.substr(nm.size() - 4) == ".csv") waves.push_back(e.path().string());
  }
  std::sort(waves.begin(), waves.end());
  std::vector<double> wlat;
  for (auto& w : waves) {
    const std::string b = std::filesystem::path(w).filename().string();
    const size_t a = b.find('_'), c = b.find('_', a + 1);
    wlat.push_back(std::stod(b.substr(a + 1, c - a - 1)));
  }
  std::vector<WaveRecord> recs(waves.size());
  tbb::parallel_for(size_t(0), waves.size(), [&](size_t k) { recs[k] = read_wave_csv(waves[k]); });

  Json G = Json::load(outdir() + "/reg_geometry.json");
  std::vector<Json> g(G.elems().begin(), G.elems().end());
  std::stable_sort(g.begin(), g.end(), [](const Json& a, const Json& b) { return a.at("n").num() > b.at("n").num(); });
  std::vector<Json> keep;
  for (auto& r : g) {
    auto x = r.at("x").nums(), y = r.at("y").nums();
    bool dup = false;
    for (auto& k : keep) {
      auto kx = k.at("x").nums(), ky = k.at("y").nums();
      double mn = HUGE_VAL;
      for (size_t i = 0; i < x.size(); ++i)
        for (size_t j = 0; j < kx.size(); ++j) mn = std::min(mn, std::hypot(x[i] - kx[j], y[i] - ky[j]));
      if (mn < 100.0) { dup = true; break; }
    }
    if (dup) {
      std::printf("dropped as a duplicate: %s %s\n", r.at("id").str().c_str(), r.at("name").is_null() ? "None" : r.at("name").str().c_str());
      continue;
    }
    keep.push_back(r);
  }
  std::stable_sort(keep.begin(), keep.end(), [](const Json& a, const Json& b) { return a.at("lat").num() > b.at("lat").num(); });
  std::vector<Beach> B;
  for (auto& r : keep) {
    if (!only.empty() && std::find(only.begin(), only.end(), r.at("id").str()) == only.end()) continue;
    Beach b;
    b.r = r;
    B.push_back(std::move(b));
  }
  // forcing and zero-drift offset per beach (parallel), then the random draws in the order of the Python loop
  tbb::parallel_for(size_t(0), B.size(), [&](size_t k) {
    auto& b = B[k];
    const double lat = b.r.at("lat").num();
    size_t wi = 0;
    for (size_t j = 1; j < wlat.size(); ++j)
      if (std::abs(wlat[j] - lat) < std::abs(wlat[wi] - lat)) wi = j;
    b.wfile = waves[wi];
    b.f = load_forcing(recs[wi], b.r.at("normal_azimuth_deg").num(), DTF);
    b.delta = zero_drift(b.f.E, b.f.phi, 30.0, 6001, 10);
    b.wy = cut_years(b.f, b.delta);
  });
  Pcg64 rng(7);
  for (auto& b : B) {
    b.order = draw_order(rng, M, SPIN + NYEARS, b.wy.nwy);
    auto W0 = b.r.at("width").nums();
    size_t nok = 0;
    for (double w : W0) nok += w >= WMIN;
    b.skip = nok < 3;
    if (!b.skip) {
      b.u.resize(M);
      for (auto& x : b.u) x = rng.uniform();
    }
  }
  const auto ym = years_mid();
  tbb::parallel_for(size_t(0), B.size(), [&](size_t kb) {
    auto& b = B[kb];
    const auto& r = b.r;
    auto W0 = r.at("width").nums();
    std::vector<char> ok(W0.size());
    std::vector<double> W0ok;
    size_t nnar = 0;
    for (size_t i = 0; i < W0.size(); ++i) {
      ok[i] = W0[i] >= WMIN;
      if (ok[i]) W0ok.push_back(W0[i]);
      else ++nnar;
    }
    Json o = Json::object();
    for (const char* k : {"id", "name", "lat", "lon", "length", "n", "normal_azimuth_deg"}) o[k] = r.at(k);
    o["delta_deg"] = Json(degrees(b.delta));
    o["width_median"] = Json(np_median(W0));
    o["width_min"] = Json(*std::min_element(W0.begin(), W0.end()));
    o["width_p10"] = Json(quantile(W0, 0.1));
    o["share_narrow_now"] = Json(double(nnar) / double(W0.size()));
    o["width_source"] = r.at("width_source");
    const std::string bn = std::filesystem::path(b.wfile).filename().string();
    o["wave_point"] = Json(bn.substr(5, bn.size() - 9));
    const std::string st = station(r.at("lat").num());
    o["station"] = Json(st);
    o["mean_E"] = Json(pairwise_sum(b.f.E.data(), b.f.E.size()) / double(b.f.E.size()));
    o["res"] = Json::object();
    if (b.skip) {
      o["skip"] = Json("fewer than 3 transects wider than 10 m");
      b.out = o;
      return;
    }
    const int n = int(r.at("n").integer());
    const size_t nok = W0ok.size(), Y = NYEARS;
    Json res = Json::object();
    for (auto& p : SETS) {
      Coefs c{DC, p.kappa, p.a, B_EQ, p.ce, p.ca};
      auto e = year_ensemble(b.wy.Ey, b.wy.Py, b.order, n, 50.0, c, DTF, SPIN);
      auto ref = mean_lead_f32(e.smean.data(), M * Y, n);
      Nd<float> sm({M, Y, nok});
      for (size_t k = 0; k < M * Y; ++k) {
        size_t j = 0;
        for (int i = 0; i < n; ++i)
          if (ok[i]) sm.v[k * nok + j++] = e.smin.v[k * n + i] - ref[i];
      }
      // smin[:, :, ok] of numpy is laid out transect-major (strides (Y, 1, M*Y)): the std over (0, 1) is then the
      // pairwise std of each contiguous block of M*Y values
      std::vector<float> sd(nok), blk(M * Y);
      for (size_t j = 0; j < nok; ++j) {
        for (size_t k = 0; k < M * Y; ++k) blk[k] = sm.v[k * nok + j];
        sd[j] = std_f32(blk.data(), M * Y);
      }
      o["sd_annual_min_" + p.name] = Json(double(mean_f32(sd.data(), nok)));
      auto riseB = [&](const std::string& stn, const std::string& sc) {
        auto R = sea_level().rise(stn, sc, ym, b.u);
        for (auto& x : R.v) x = F * x;
        return R;
      };
      for (const char* sc : {"ssp126", "ssp245", "ssp585"}) {
        auto Bm = riseB(st, sc);
        res[std::string(sc) + "|" + p.name] = stats(first_loss(sm, W0ok, &Bm), M, nok);
      }
      res["none|" + p.name] = stats(first_loss(sm, W0ok, nullptr), M, nok);
      {
        auto Bm = riseB("mukho", "ssp245");
        res["ssp245mukho|" + p.name] = stats(first_loss(sm, W0ok, &Bm), M, nok);
      }
      if (p.name == "calibrated" && r.at("width_source").str() == "image") {
        std::vector<double> wo;
        bool fin = true;
        for (auto& x : r.at("width_osm").elems()) {
          wo.push_back(x.is_null() ? std::nan("") : x.num());
          fin = fin && std::isfinite(wo.back());
        }
        if (fin) {
          std::vector<double> wook;
          size_t cnt = 0;
          for (size_t i = 0; i < wo.size(); ++i)
            if (ok[i]) { wook.push_back(std::max(wo[i], WMIN)); cnt += wo[i] >= WMIN; }
          if (double(cnt) / double(nok) > 0.8) {
            auto Bm = riseB(st, "ssp245");
            res["ssp245map|calibrated"] = stats(first_loss(sm, wook, &Bm), M, nok);
            o["width_map_median"] = Json(np_median(wo));
          }
        }
      }
    }
    o["res"] = res;
    b.out = o;
  });
  Json all = Json::array();
  for (auto& b : B) {
    const auto& o = b.out;
    auto get = [&](const std::string& k, const char* f) -> std::string {
      if (!o.at("res").has(k)) return std::string(f) == "year_10" ? "None" : "-1.00";
      const Json& v = o.at("res").at(k).at(f);
      char buf[32];
      if (std::string(f) == "year_10") return v.is_null() ? "None" : repr(v.num());
      std::snprintf(buf, sizeof buf, "%.2f", v.num());
      return buf;
    };
    // (name or "-")[:20] padded to 20 characters (code points, not bytes)
    std::string nm = o.at("name").is_null() || o.at("name").str().empty() ? "-" : o.at("name").str();
    {
      size_t cp = 0, i = 0;
      while (i < nm.size() && cp < 20) {
        const unsigned char ch = nm[i];
        i += ch < 0x80 ? 1 : ch < 0xE0 ? 2 : ch < 0xF0 ? 3 : 4;
        ++cp;
      }
      nm = nm.substr(0, i);
      nm.append(20 - cp, ' ');
    }
    std::printf("%s %-20s n %3lld Wmed %3.0f min %3.0f delta %5.1f %s/%s | ssp245 share 2100: cal %s ideal %s | no rise %s | yr10 %s\n",
                o.at("id").str().c_str(), nm.c_str(), (long long)o.at("n").integer(), o.at("width_median").num(), o.at("width_min").num(),
                o.at("delta_deg").num(), o.at("wave_point").str().c_str(), o.at("station").str().c_str(),
                get("ssp245|calibrated", "share_2100").c_str(), get("ssp245|idealised", "share_2100").c_str(),
                get("none|calibrated", "share_2100").c_str(), get("ssp245|calibrated", "year_10").c_str());
    all.push(o);
  }
  if (only.empty()) save_json(all, outdir() + "/reg_vuln.json", false);
  std::printf("seconds %.0f\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

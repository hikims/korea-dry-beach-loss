// Random streams of the calibration drivers, for cpp/tests/check_calibration.py:
//   numpy default_rng(seed).standard_normal (ziggurat) and rng.choice(n, n) of the block bootstrap.
// Writes cpp/tests/out/calibration_selftest.npz.
#include <filesystem>

#include "coast/calibration/site.hpp"
#include "coast/paths.hpp"

using namespace coast;
using namespace coast::cal;

int main() {
  const std::string root = project_root();
  std::filesystem::create_directories(root + "/cpp/tests/out");
  Npz z;
  for (uint64_t seed : {10ULL, 13ULL, 20261208ULL}) {
    Pcg64 rng(seed);
    std::vector<double> v(200000);
    for (auto& x : v) x = np_standard_normal(rng);
    z.add("normal_" + std::to_string(seed), v);
  }
  for (int seed : {0, 1, 63, 79}) {
    Pcg64 rng(1000 + seed);
    std::vector<int64_t> pick(36);
    for (auto& p : pick) p = rng.integers(0, 36);
    z.add("choice36_" + std::to_string(seed), pick);
    Pcg64 r2(1000 + seed);
    std::vector<int64_t> p2(18);
    for (auto& p : p2) p = r2.integers(0, 18);
    z.add("choice18_" + std::to_string(seed), p2);
  }
  z.save(root + "/cpp/tests/out/calibration_selftest.npz");
  return 0;
}

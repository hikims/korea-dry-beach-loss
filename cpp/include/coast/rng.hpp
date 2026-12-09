// Random number generators that reproduce the streams of the former Python code.
//
//  NumbaRandom : np.random.* inside numba-compiled functions after np.random.seed(seed)
//                (MT19937 init_genrand, 53-bit doubles, Marsaglia polar normals with a cached second value,
//                exponential = -log(1 - U)).
//  Pcg64       : numpy.random.default_rng(seed) (SeedSequence + PCG64 XSL-RR) for random(), integers() and
//                uniform(). Normal and exponential variates of numpy's Generator use ziggurat tables and are
//                not reproduced bit for bit; normal() and exponential() here use other exact methods.
#pragma once
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace coast {

class NumbaRandom {
 public:
  explicit NumbaRandom(uint32_t seed) : mt_(seed) {}
  double random() {
    uint32_t a = mt_() >> 5, b = mt_() >> 6;
    return (a * 67108864.0 + b) / 9007199254740992.0;
  }
  double normal() {
    if (has_gauss_) {
      has_gauss_ = false;
      return gauss_;
    }
    double x1, x2, r2;
    do {
      x1 = 2.0 * random() - 1.0;
      x2 = 2.0 * random() - 1.0;
      r2 = x1 * x1 + x2 * x2;
    } while (!(r2 < 1.0 && r2 != 0.0));
    double f = std::sqrt(-2.0 * std::log(r2) / r2);
    gauss_ = f * x1;
    has_gauss_ = true;
    return f * x2;
  }
  double exponential() { return -std::log(1.0 - random()); }

 private:
  std::mt19937 mt_;
  bool has_gauss_ = false;
  double gauss_ = 0.0;
};

class Pcg64 {
 public:
  explicit Pcg64(uint64_t seed);
  uint64_t next64();
  uint32_t next32();
  double random() { return double(next64() >> 11) * (1.0 / 9007199254740992.0); }
  double uniform(double lo = 0.0, double hi = 1.0) { return lo + (hi - lo) * random(); }
  // integers(low, high) of numpy (high exclusive), Lemire's method on 32 bits when the range fits
  int64_t integers(int64_t low, int64_t high);
  // standard normal (polar method on random(); not numpy's ziggurat stream)
  double normal();
  double exponential() { return -std::log1p(-random()); }

 private:
  unsigned __int128 state_, inc_;
  bool has32_ = false;
  uint32_t u32_ = 0;
  bool has_gauss_ = false;
  double gauss_ = 0.0;
};

// SeedSequence(entropy).generate_state(n_words, uint32)
std::vector<uint32_t> seed_sequence_state(uint64_t entropy, int n_words32);

}  // namespace coast

#include "coast/rng.hpp"

namespace coast {

namespace {
constexpr uint32_t INIT_A = 0x43b0d7e5u, MULT_A = 0x931e8875u, INIT_B = 0x8b51f9ddu, MULT_B = 0x58f38dedu;
constexpr uint32_t MIX_MULT_L = 0xca01f9ddu, MIX_MULT_R = 0x4973f715u;
constexpr int XSHIFT = 16, POOL = 4;
}  // namespace

std::vector<uint32_t> seed_sequence_state(uint64_t entropy, int n_words32) {
  std::vector<uint32_t> ent;
  if (entropy == 0) ent.push_back(0);
  while (entropy) {
    ent.push_back(uint32_t(entropy & 0xffffffffu));
    entropy >>= 32;
  }
  uint32_t hc = INIT_A;
  auto hashmix = [&](uint32_t v) {
    v ^= hc;
    hc *= MULT_A;
    v *= hc;
    v ^= v >> XSHIFT;
    return v;
  };
  auto mix = [](uint32_t x, uint32_t y) {
    uint32_t r = MIX_MULT_L * x - MIX_MULT_R * y;
    r ^= r >> XSHIFT;
    return r;
  };
  uint32_t pool[POOL];
  for (int i = 0; i < POOL; ++i) pool[i] = hashmix(i < (int)ent.size() ? ent[i] : 0u);
  for (int s = 0; s < POOL; ++s)
    for (int d = 0; d < POOL; ++d)
      if (s != d) pool[d] = mix(pool[d], hashmix(pool[s]));
  for (size_t s = POOL; s < ent.size(); ++s)
    for (int d = 0; d < POOL; ++d) pool[d] = mix(pool[d], hashmix(ent[s]));
  std::vector<uint32_t> out(n_words32);
  uint32_t hb = INIT_B;
  for (int i = 0; i < n_words32; ++i) {
    uint32_t v = pool[i % POOL];
    v ^= hb;
    hb *= MULT_B;
    v *= hb;
    v ^= v >> XSHIFT;
    out[i] = v;
  }
  return out;
}

namespace {
const unsigned __int128 PCG_MULT = ((unsigned __int128)0x2360ed051fc65da4ull << 64) | 0x4385df649fccf645ull;
}

Pcg64::Pcg64(uint64_t seed) {
  auto w = seed_sequence_state(seed, 8);
  uint64_t v[4];
  for (int k = 0; k < 4; ++k) v[k] = uint64_t(w[2 * k]) | (uint64_t(w[2 * k + 1]) << 32);
  unsigned __int128 initstate = ((unsigned __int128)v[0] << 64) | v[1];
  unsigned __int128 initseq = ((unsigned __int128)v[2] << 64) | v[3];
  state_ = 0;
  inc_ = (initseq << 1) | 1;
  state_ = state_ * PCG_MULT + inc_;
  state_ += initstate;
  state_ = state_ * PCG_MULT + inc_;
}

uint64_t Pcg64::next64() {
  state_ = state_ * PCG_MULT + inc_;
  uint64_t hi = uint64_t(state_ >> 64), lo = uint64_t(state_);
  uint64_t x = hi ^ lo;
  unsigned rot = unsigned(hi >> 58);
  return (x >> rot) | (x << ((-rot) & 63));
}

uint32_t Pcg64::next32() {
  if (has32_) {
    has32_ = false;
    return u32_;
  }
  uint64_t n = next64();
  has32_ = true;
  u32_ = uint32_t(n >> 32);
  return uint32_t(n & 0xffffffffu);
}

int64_t Pcg64::integers(int64_t low, int64_t high) {
  uint64_t rng = uint64_t(high - low - 1);
  if (rng == 0) return low;
  if (rng <= 0xffffffffull) {
    if (rng == 0xffffffffull) return low + int64_t(next32());
    uint32_t rexcl = uint32_t(rng) + 1;
    uint64_t m = uint64_t(next32()) * rexcl;
    uint32_t left = uint32_t(m);
    if (left < rexcl) {
      uint32_t thr = (0xffffffffu - uint32_t(rng)) % rexcl;
      while (left < thr) {
        m = uint64_t(next32()) * rexcl;
        left = uint32_t(m);
      }
    }
    return low + int64_t(m >> 32);
  }
  // 64-bit Lemire
  uint64_t rexcl = rng + 1;
  unsigned __int128 m = (unsigned __int128)next64() * rexcl;
  uint64_t left = uint64_t(m);
  if (left < rexcl) {
    uint64_t thr = (0 - rexcl) % rexcl;
    while (left < thr) {
      m = (unsigned __int128)next64() * rexcl;
      left = uint64_t(m);
    }
  }
  return low + int64_t(m >> 64);
}

double Pcg64::normal() {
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

}  // namespace coast

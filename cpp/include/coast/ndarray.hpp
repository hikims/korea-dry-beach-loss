// Small C-ordered n-dimensional array, enough for the result arrays that go to .npz files.
#pragma once
#include <cstddef>
#include <initializer_list>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "coast/npy.hpp"

namespace coast {

template <class T>
struct Nd {
  std::vector<size_t> shape;
  std::vector<T> v;

  Nd() = default;
  explicit Nd(std::vector<size_t> sh, T fill = T()) : shape(std::move(sh)), v(count(shape), fill) {}
  Nd(std::vector<size_t> sh, std::vector<T> data) : shape(std::move(sh)), v(std::move(data)) {
    if (v.size() != count(shape)) throw std::runtime_error("Nd: size mismatch");
  }
  static size_t count(const std::vector<size_t>& s) {
    size_t n = 1;
    for (auto x : s) n *= x;
    return n;
  }
  static Nd from(const Array& a) { return Nd(a.shape, a.as<T>()); }

  size_t size() const { return v.size(); }
  size_t dim(size_t k) const { return shape.at(k); }
  T* data() { return v.data(); }
  const T* data() const { return v.data(); }

  T& operator()(size_t i) { return v[i]; }
  const T& operator()(size_t i) const { return v[i]; }
  T& operator()(size_t i, size_t j) { return v[i * shape[1] + j]; }
  const T& operator()(size_t i, size_t j) const { return v[i * shape[1] + j]; }
  T& operator()(size_t i, size_t j, size_t k) { return v[(i * shape[1] + j) * shape[2] + k]; }
  const T& operator()(size_t i, size_t j, size_t k) const { return v[(i * shape[1] + j) * shape[2] + k]; }
  T* row(size_t i) { return v.data() + i * (v.size() / shape[0]); }
  const T* row(size_t i) const { return v.data() + i * (v.size() / shape[0]); }
  T* row(size_t i, size_t j) { return v.data() + (i * shape[1] + j) * shape[2]; }
  const T* row(size_t i, size_t j) const { return v.data() + (i * shape[1] + j) * shape[2]; }

  template <class U> Nd<U> cast() const {
    Nd<U> o;
    o.shape = shape;
    o.v.assign(v.begin(), v.end());
    return o;
  }
};

template <class T> void npz_add(Npz& z, const std::string& name, const Nd<T>& a) { z.add(name, a.v.data(), a.shape); }

}  // namespace coast

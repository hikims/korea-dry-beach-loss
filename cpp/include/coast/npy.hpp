// Reading and writing of numpy .npy / .npz files (the exchange format with the Python figure scripts).
// Supported dtypes: <f8 <f4 <i8 <i4 <i2 <u1 |b1 <M8[s] <M8[h] <M8[D] <U* (read only).
#pragma once
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace coast {

struct Array {
  std::string descr;              // numpy dtype descriptor, e.g. "<f8"
  std::vector<size_t> shape;
  std::vector<char> data;         // C order
  size_t itemsize = 0;

  size_t size() const {
    size_t n = 1;
    for (auto s : shape) n *= s;
    return n;
  }
  size_t dim(int k) const { return shape.at(k < 0 ? shape.size() + k : k); }
  bool is_float() const { return descr[1] == 'f'; }

  // numeric contents converted to T (datetime64 gives the raw integer count of its unit)
  template <class T> std::vector<T> as() const;
  std::vector<std::string> strings() const;  // <U* arrays
  double scalar() const { return as<double>().at(0); }
};

using NpzMap = std::map<std::string, Array>;

Array load_npy(const std::string& path);
NpzMap load_npz(const std::string& path);

template <class T> std::string descr_of();

// Writer for .npz archives (deflate-compressed like np.savez_compressed).
class Npz {
 public:
  explicit Npz(bool compress = true) : compress_(compress) {}
  template <class T>
  void add(const std::string& name, const std::vector<T>& v, std::vector<size_t> shape = {}) {
    if (shape.empty()) shape = {v.size()};
    add_raw(name, descr_of<T>(), sizeof(T), shape, reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T));
  }
  template <class T>
  void add(const std::string& name, const T* p, std::vector<size_t> shape) {
    size_t n = 1;
    for (auto s : shape) n *= s;
    add_raw(name, descr_of<T>(), sizeof(T), shape, reinterpret_cast<const char*>(p), n * sizeof(T));
  }
  template <class T> void scalar(const std::string& name, T x) {
    add_raw(name, descr_of<T>(), sizeof(T), {}, reinterpret_cast<const char*>(&x), sizeof(T));
  }
  void add_raw(const std::string& name, const std::string& descr, size_t itemsize, const std::vector<size_t>& shape,
               const char* p, size_t nbytes);
  void save(const std::string& path) const;

 private:
  struct Entry { std::string name; std::vector<char> bytes; };
  std::vector<Entry> entries_;
  bool compress_;
};

void save_npy(const std::string& path, const std::string& descr, const std::vector<size_t>& shape, const char* p,
              size_t nbytes);

}  // namespace coast

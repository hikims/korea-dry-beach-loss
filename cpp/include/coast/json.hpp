// Minimal JSON value with parser and writer (keys keep insertion order, like Python dicts).
// The writer follows json.dump(indent=1): NaN/Infinity are written as in Python.
#pragma once
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace coast {

class Json {
 public:
  enum Type { Null, Bool, Number, Int, String, Array, Object };

  Json() : t_(Null) {}
  Json(std::nullptr_t) : t_(Null) {}
  Json(bool b) : t_(Bool), b_(b) {}
  Json(double x) : t_(Number), x_(x) {}
  Json(float x) : t_(Number), x_(x) {}
  Json(int x) : t_(Int), i_(x) {}
  Json(long x) : t_(Int), i_(x) {}
  Json(long long x) : t_(Int), i_(x) {}
  Json(unsigned x) : t_(Int), i_(x) {}
  Json(unsigned long x) : t_(Int), i_((int64_t)x) {}
  Json(unsigned long long x) : t_(Int), i_((int64_t)x) {}
  Json(const char* s) : t_(String), s_(s) {}
  Json(std::string s) : t_(String), s_(std::move(s)) {}
  template <class T>
  Json(const std::vector<T>& v) : t_(Array) {
    for (auto& x : v) a_.emplace_back(Json(x));
  }

  static Json array() { Json j; j.t_ = Array; return j; }
  static Json object() { Json j; j.t_ = Object; return j; }
  // NaN -> null (for values that Python stored as None)
  static Json num_or_null(double x) { return std::isfinite(x) ? Json(x) : Json(); }

  Type type() const { return t_; }
  bool is_null() const { return t_ == Null; }
  bool is_number() const { return t_ == Number || t_ == Int; }
  bool is_object() const { return t_ == Object; }
  bool is_array() const { return t_ == Array; }
  bool is_string() const { return t_ == String; }

  double num() const {
    if (t_ == Number) return x_;
    if (t_ == Int) return double(i_);
    if (t_ == Null) return std::nan("");
    throw std::runtime_error("json: not a number");
  }
  int64_t integer() const { return t_ == Int ? i_ : (int64_t)num(); }
  bool boolean() const { return b_; }
  const std::string& str() const { return s_; }
  std::vector<double> nums() const {
    std::vector<double> v;
    for (auto& x : a_) v.push_back(x.num());
    return v;
  }

  // object access
  Json& operator[](const std::string& k) {
    if (t_ == Null) t_ = Object;
    for (auto& kv : o_)
      if (kv.first == k) return kv.second;
    o_.emplace_back(k, Json());
    return o_.back().second;
  }
  const Json& at(const std::string& k) const {
    for (auto& kv : o_)
      if (kv.first == k) return kv.second;
    throw std::runtime_error("json: missing key " + k);
  }
  bool has(const std::string& k) const {
    for (auto& kv : o_)
      if (kv.first == k) return true;
    return false;
  }
  const std::vector<std::pair<std::string, Json>>& items() const { return o_; }

  // array access
  void push(Json v) {
    if (t_ == Null) t_ = Array;
    a_.push_back(std::move(v));
  }
  size_t size() const { return t_ == Array ? a_.size() : o_.size(); }
  const Json& operator[](size_t i) const { return a_.at(i); }
  Json& operator[](size_t i) { return a_.at(i); }
  const std::vector<Json>& elems() const { return a_; }

  std::string dump(int indent = 1) const;
  static Json parse(const std::string& text);
  static Json load(const std::string& path);
  void save(const std::string& path, int indent = 1) const;

 private:
  void write(std::string& out, int indent, int level) const;
  Type t_;
  bool b_ = false;
  double x_ = 0.0;
  int64_t i_ = 0;
  std::string s_;
  std::vector<Json> a_;
  std::vector<std::pair<std::string, Json>> o_;
};

// shortest round-trip representation of a double, as Python's repr
std::string repr(double x);

}  // namespace coast

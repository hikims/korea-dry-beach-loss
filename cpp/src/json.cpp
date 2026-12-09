#include "coast/json.hpp"

#include <charconv>
#include <cstring>
#include <fstream>
#include <sstream>

namespace coast {

std::string repr(double x) {
  // Python's float repr: shortest round-trip digits; fixed notation for decimal exponents -4 .. 15, else d.ddde+XX
  if (std::isnan(x)) return "NaN";
  if (std::isinf(x)) return x > 0 ? "Infinity" : "-Infinity";
  char buf[64];
  auto r = std::to_chars(buf, buf + sizeof(buf), x, std::chars_format::scientific);
  std::string s(buf, r.ptr);
  const size_t e = s.find('e');
  const int ex = std::atoi(s.c_str() + e + 1);
  std::string mant = s.substr(0, e);
  const bool neg = mant[0] == '-';
  if (neg) mant = mant.substr(1);
  std::string dig;
  for (char c : mant)
    if (c != '.') dig += c;
  std::string out;
  if (ex < -4 || ex >= 16) {
    out = dig.substr(0, 1) + (dig.size() > 1 ? "." + dig.substr(1) : "");
    char eb[16];
    std::snprintf(eb, sizeof eb, "e%c%02d", ex < 0 ? '-' : '+', std::abs(ex));
    out += eb;
  } else if (ex < 0) {
    out = "0." + std::string(size_t(-ex - 1), '0') + dig;
  } else if (size_t(ex) + 1 >= dig.size()) {
    out = dig + std::string(size_t(ex) + 1 - dig.size(), '0') + ".0";
  } else {
    out = dig.substr(0, size_t(ex) + 1) + "." + dig.substr(size_t(ex) + 1);
  }
  return neg ? "-" + out : out;
}

namespace {
void esc(std::string& out, const std::string& s) {
  out += '"';
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\t': out += "\\t"; break;
      case '\r': out += "\\r"; break;
      default:
        if (c < 0x20) {
          char b[8];
          std::snprintf(b, sizeof b, "\\u%04x", c);
          out += b;
        } else {
          out += char(c);  // UTF-8 kept as is (ensure_ascii=False)
        }
    }
  }
  out += '"';
}
}  // namespace

void Json::write(std::string& out, int indent, int level) const {
  auto nl = [&](int l) {
    if (indent >= 0) {
      out += '\n';
      out.append(size_t(indent * l), ' ');
    }
  };
  switch (t_) {
    case Null: out += "null"; break;
    case Bool: out += b_ ? "true" : "false"; break;
    case Int: out += std::to_string(i_); break;
    case Number: out += repr(x_); break;
    case String: esc(out, s_); break;
    case Array:
      if (a_.empty()) { out += "[]"; break; }
      out += '[';
      for (size_t i = 0; i < a_.size(); ++i) {
        nl(level + 1);
        a_[i].write(out, indent, level + 1);
        if (i + 1 < a_.size()) out += indent >= 0 ? "," : ", ";
      }
      nl(level);
      out += ']';
      break;
    case Object:
      if (o_.empty()) { out += "{}"; break; }
      out += '{';
      for (size_t i = 0; i < o_.size(); ++i) {
        nl(level + 1);
        esc(out, o_[i].first);
        out += ": ";
        o_[i].second.write(out, indent, level + 1);
        if (i + 1 < o_.size()) out += indent >= 0 ? "," : ", ";
      }
      nl(level);
      out += '}';
      break;
  }
}

std::string Json::dump(int indent) const {
  std::string s;
  write(s, indent, 0);
  return s;
}

void Json::save(const std::string& path, int indent) const {
  std::ofstream f(path);
  if (!f) throw std::runtime_error("cannot write " + path);
  f << dump(indent);
}

namespace {
struct Parser {
  const std::string& s;
  size_t i = 0;
  void ws() {
    while (i < s.size() && std::isspace((unsigned char)s[i])) ++i;
  }
  [[noreturn]] void fail(const char* m) { throw std::runtime_error(std::string("json parse: ") + m + " at " + std::to_string(i)); }
  bool lit(const char* w) {
    size_t n = std::strlen(w);
    if (s.compare(i, n, w) == 0) { i += n; return true; }
    return false;
  }
  std::string str() {
    std::string out;
    ++i;
    while (i < s.size() && s[i] != '"') {
      char c = s[i++];
      if (c == '\\') {
        char e = s[i++];
        switch (e) {
          case 'n': out += '\n'; break;
          case 't': out += '\t'; break;
          case 'r': out += '\r'; break;
          case 'b': out += '\b'; break;
          case 'f': out += '\f'; break;
          case 'u': {
            unsigned cp = std::stoul(s.substr(i, 4), nullptr, 16);
            i += 4;
            if (cp >= 0xD800 && cp < 0xDC00 && s.compare(i, 2, "\\u") == 0) {
              unsigned lo = std::stoul(s.substr(i + 2, 4), nullptr, 16);
              i += 6;
              cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            }
            if (cp < 0x80) out += char(cp);
            else if (cp < 0x800) { out += char(0xC0 | (cp >> 6)); out += char(0x80 | (cp & 0x3F)); }
            else if (cp < 0x10000) { out += char(0xE0 | (cp >> 12)); out += char(0x80 | ((cp >> 6) & 0x3F)); out += char(0x80 | (cp & 0x3F)); }
            else { out += char(0xF0 | (cp >> 18)); out += char(0x80 | ((cp >> 12) & 0x3F)); out += char(0x80 | ((cp >> 6) & 0x3F)); out += char(0x80 | (cp & 0x3F)); }
            break;
          }
          default: out += e;
        }
      } else {
        out += c;
      }
    }
    ++i;
    return out;
  }
  Json value() {
    ws();
    if (i >= s.size()) fail("unexpected end");
    char c = s[i];
    if (c == '{') {
      ++i;
      Json o = Json::object();
      ws();
      if (s[i] == '}') { ++i; return o; }
      while (true) {
        ws();
        std::string k = str();
        ws();
        if (s[i++] != ':') fail("expected :");
        o[k] = value();
        ws();
        if (s[i] == ',') { ++i; continue; }
        if (s[i] == '}') { ++i; return o; }
        fail("expected , or }");
      }
    }
    if (c == '[') {
      ++i;
      Json a = Json::array();
      ws();
      if (s[i] == ']') { ++i; return a; }
      while (true) {
        a.push(value());
        ws();
        if (s[i] == ',') { ++i; continue; }
        if (s[i] == ']') { ++i; return a; }
        fail("expected , or ]");
      }
    }
    if (c == '"') return Json(str());
    if (lit("true")) return Json(true);
    if (lit("false")) return Json(false);
    if (lit("null")) return Json();
    if (lit("NaN")) return Json(std::nan(""));
    if (lit("Infinity")) return Json(HUGE_VAL);
    if (lit("-Infinity")) return Json(-HUGE_VAL);
    size_t j = i;
    bool isint = true;
    while (j < s.size() && (std::isdigit((unsigned char)s[j]) || std::strchr("+-.eE", s[j]))) {
      if (std::strchr(".eE", s[j])) isint = false;
      ++j;
    }
    std::string num = s.substr(i, j - i);
    i = j;
    if (isint && num.size() < 18) return Json((long long)std::stoll(num));
    double x;
    std::from_chars(num.data(), num.data() + num.size(), x);
    return Json(x);
  }
};
}  // namespace

Json Json::parse(const std::string& text) {
  Parser p{text};
  return p.value();
}

Json Json::load(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return parse(ss.str());
}

}  // namespace coast

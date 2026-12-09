#include "coast/npy.hpp"

#include <zlib.h>

#include <cstring>
#include <fstream>
#include <sstream>

namespace coast {

namespace {

std::vector<char> read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

size_t item_size(const std::string& d) {
  if (d.size() < 3) throw std::runtime_error("bad dtype " + d);
  char k = d[1];
  if (k == 'M' || k == 'm') return 8;
  if (k == 'U') return 4 * std::stoul(d.substr(2));
  if (k == 'S') return std::stoul(d.substr(2));
  return std::stoul(d.substr(2));
}

// parse the python dict literal of the npy header
Array parse_npy(const char* p, size_t n) {
  if (n < 10 || std::memcmp(p, "\x93NUMPY", 6) != 0) throw std::runtime_error("not an npy file");
  int major = (unsigned char)p[6];
  size_t hlen, off;
  if (major == 1) {
    hlen = (unsigned char)p[8] | ((unsigned char)p[9] << 8);
    off = 10;
  } else {
    hlen = (unsigned char)p[8] | ((unsigned char)p[9] << 8) | ((unsigned char)p[10] << 16) | ((size_t)(unsigned char)p[11] << 24);
    off = 12;
  }
  std::string h(p + off, hlen);
  Array a;
  auto q = h.find("'descr'");
  auto s1 = h.find('\'', q + 7);
  auto s2 = h.find('\'', s1 + 1);
  a.descr = h.substr(s1 + 1, s2 - s1 - 1);
  if (a.descr[0] == '=') a.descr[0] = '<';
  if (a.descr[0] == '>') throw std::runtime_error("big-endian npy not supported");
  if (h.find("'fortran_order': True") != std::string::npos) throw std::runtime_error("fortran order not supported");
  auto sp = h.find("'shape'");
  auto b1 = h.find('(', sp), b2 = h.find(')', b1);
  std::string sh = h.substr(b1 + 1, b2 - b1 - 1);
  std::stringstream ss(sh);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    size_t i = tok.find_first_not_of(" ");
    if (i == std::string::npos) continue;
    a.shape.push_back(std::stoull(tok.substr(i)));
  }
  a.itemsize = item_size(a.descr);
  size_t nb = a.size() * a.itemsize;
  if (off + hlen + nb > n) throw std::runtime_error("truncated npy data");
  a.data.assign(p + off + hlen, p + off + hlen + nb);
  return a;
}

std::vector<char> npy_bytes(const std::string& descr, const std::vector<size_t>& shape, const char* p, size_t nbytes) {
  std::string sh = "(";
  for (size_t i = 0; i < shape.size(); ++i) sh += std::to_string(shape[i]) + (shape.size() == 1 ? "," : (i + 1 < shape.size() ? ", " : ""));
  sh += ")";
  std::string h = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': " + sh + ", }";
  size_t tot = 10 + h.size() + 1;
  size_t pad = (64 - tot % 64) % 64;
  h += std::string(pad, ' ') + "\n";
  std::vector<char> out;
  out.reserve(10 + h.size() + nbytes);
  const char magic[] = "\x93NUMPY\x01\x00";
  out.insert(out.end(), magic, magic + 8);
  out.push_back(char(h.size() & 0xff));
  out.push_back(char((h.size() >> 8) & 0xff));
  out.insert(out.end(), h.begin(), h.end());
  out.insert(out.end(), p, p + nbytes);
  return out;
}

uint16_t rd16(const char* p) { return (unsigned char)p[0] | ((unsigned char)p[1] << 8); }
uint32_t rd32(const char* p) { return rd16(p) | ((uint32_t)rd16(p + 2) << 16); }
uint64_t rd64(const char* p) { return rd32(p) | ((uint64_t)rd32(p + 4) << 32); }
void wr16(std::vector<char>& v, uint16_t x) { v.push_back(char(x & 0xff)); v.push_back(char(x >> 8)); }
void wr32(std::vector<char>& v, uint32_t x) { wr16(v, x & 0xffff); wr16(v, x >> 16); }

}  // namespace

template <class T> std::vector<T> Array::as() const {
  size_t n = size();
  std::vector<T> out(n);
  const char* p = data.data();
  const std::string& d = descr;
  auto conv = [&](auto tag) {
    using S = decltype(tag);
    for (size_t i = 0; i < n; ++i) {
      S x;
      std::memcpy(&x, p + i * sizeof(S), sizeof(S));
      out[i] = static_cast<T>(x);
    }
  };
  if (d == "<f8") conv(double());
  else if (d == "<f4") conv(float());
  else if (d == "<i8" || d[1] == 'M' || d[1] == 'm') conv(int64_t());
  else if (d == "<i4") conv(int32_t());
  else if (d == "<i2") conv(int16_t());
  else if (d == "|i1") conv(int8_t());
  else if (d == "<u8") conv(uint64_t());
  else if (d == "<u4") conv(uint32_t());
  else if (d == "<u2") conv(uint16_t());
  else if (d == "|u1" || d == "|b1") conv(uint8_t());
  else throw std::runtime_error("unsupported dtype for numeric access: " + d);
  return out;
}

template std::vector<double> Array::as<double>() const;
template std::vector<float> Array::as<float>() const;
template std::vector<int64_t> Array::as<int64_t>() const;
template std::vector<int32_t> Array::as<int32_t>() const;
template std::vector<int16_t> Array::as<int16_t>() const;
template std::vector<uint8_t> Array::as<uint8_t>() const;

std::vector<std::string> Array::strings() const {
  if (descr[1] != 'U') throw std::runtime_error("not a unicode array");
  size_t n = size(), nc = itemsize / 4;
  std::vector<std::string> out(n);
  for (size_t i = 0; i < n; ++i) {
    std::string s;
    for (size_t k = 0; k < nc; ++k) {
      uint32_t c = rd32(data.data() + i * itemsize + 4 * k);
      if (c == 0) break;
      if (c < 0x80) s += char(c);
      else if (c < 0x800) { s += char(0xC0 | (c >> 6)); s += char(0x80 | (c & 0x3F)); }
      else if (c < 0x10000) { s += char(0xE0 | (c >> 12)); s += char(0x80 | ((c >> 6) & 0x3F)); s += char(0x80 | (c & 0x3F)); }
      else { s += char(0xF0 | (c >> 18)); s += char(0x80 | ((c >> 12) & 0x3F)); s += char(0x80 | ((c >> 6) & 0x3F)); s += char(0x80 | (c & 0x3F)); }
    }
    out[i] = s;
  }
  return out;
}

template <> std::string descr_of<double>() { return "<f8"; }
template <> std::string descr_of<float>() { return "<f4"; }
template <> std::string descr_of<int64_t>() { return "<i8"; }
template <> std::string descr_of<int32_t>() { return "<i4"; }
template <> std::string descr_of<int16_t>() { return "<i2"; }
template <> std::string descr_of<uint8_t>() { return "|u1"; }
template <> std::string descr_of<bool>() { return "|b1"; }

Array load_npy(const std::string& path) {
  auto b = read_file(path);
  return parse_npy(b.data(), b.size());
}

NpzMap load_npz(const std::string& path) {
  auto b = read_file(path);
  const char* p = b.data();
  size_t n = b.size();
  // end of central directory
  size_t eocd = std::string::npos;
  for (size_t i = n >= 22 ? n - 22 : 0;; --i) {
    if (rd32(p + i) == 0x06054b50) { eocd = i; break; }
    if (i == 0 || n - i > 70000) break;
  }
  if (eocd == std::string::npos) throw std::runtime_error("not a zip archive: " + path);
  uint64_t nent = rd16(p + eocd + 10);
  uint64_t cdoff = rd32(p + eocd + 16);
  if (nent == 0xFFFF || cdoff == 0xFFFFFFFF) {
    size_t loc = eocd - 20;
    if (rd32(p + loc) != 0x07064b50) throw std::runtime_error("zip64 locator missing");
    uint64_t z64 = rd64(p + loc + 8);
    nent = rd64(p + z64 + 32);
    cdoff = rd64(p + z64 + 48);
  }
  NpzMap out;
  size_t q = cdoff;
  for (uint64_t e = 0; e < nent; ++e) {
    if (rd32(p + q) != 0x02014b50) throw std::runtime_error("bad central directory");
    uint16_t method = rd16(p + q + 10);
    uint64_t csize = rd32(p + q + 20), usize = rd32(p + q + 24);
    uint16_t nlen = rd16(p + q + 28), xlen = rd16(p + q + 30), clen = rd16(p + q + 32);
    uint64_t lho = rd32(p + q + 42);
    std::string name(p + q + 46, nlen);
    const char* x = p + q + 46 + nlen;
    for (size_t k = 0; k + 4 <= xlen;) {
      uint16_t id = rd16(x + k), sz = rd16(x + k + 2);
      if (id == 0x0001) {
        size_t r = k + 4;
        if (usize == 0xFFFFFFFF) { usize = rd64(x + r); r += 8; }
        if (csize == 0xFFFFFFFF) { csize = rd64(x + r); r += 8; }
        if (lho == 0xFFFFFFFF) { lho = rd64(x + r); r += 8; }
      }
      k += 4 + sz;
    }
    q += 46 + nlen + xlen + clen;
    const char* lh = p + lho;
    size_t doff = lho + 30 + rd16(lh + 26) + rd16(lh + 28);
    std::vector<char> raw(usize);
    if (method == 0) {
      std::memcpy(raw.data(), p + doff, usize);
    } else if (method == 8) {
      z_stream zs{};
      inflateInit2(&zs, -15);
      zs.next_in = (Bytef*)(p + doff);
      zs.avail_in = (uInt)csize;
      zs.next_out = (Bytef*)raw.data();
      zs.avail_out = (uInt)usize;
      int rc = inflate(&zs, Z_FINISH);
      inflateEnd(&zs);
      if (rc != Z_STREAM_END) throw std::runtime_error("inflate failed in " + path + ":" + name);
    } else {
      throw std::runtime_error("unsupported zip method");
    }
    if (name.size() > 4 && name.substr(name.size() - 4) == ".npy") name = name.substr(0, name.size() - 4);
    out[name] = parse_npy(raw.data(), raw.size());
  }
  return out;
}

void Npz::add_raw(const std::string& name, const std::string& descr, size_t, const std::vector<size_t>& shape,
                  const char* p, size_t nbytes) {
  entries_.push_back({name, npy_bytes(descr, shape, p, nbytes)});
}

void Npz::save(const std::string& path) const {
  std::vector<char> out, cd;
  for (auto& e : entries_) {
    std::string fname = e.name + ".npy";
    uint32_t crc = crc32(0L, (const Bytef*)e.bytes.data(), (uInt)e.bytes.size());
    std::vector<char> comp;
    uint16_t method = 0;
    if (compress_) {
      z_stream zs{};
      deflateInit2(&zs, 6, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY);
      comp.resize(deflateBound(&zs, e.bytes.size()));
      zs.next_in = (Bytef*)e.bytes.data();
      zs.avail_in = (uInt)e.bytes.size();
      zs.next_out = (Bytef*)comp.data();
      zs.avail_out = (uInt)comp.size();
      deflate(&zs, Z_FINISH);
      comp.resize(zs.total_out);
      deflateEnd(&zs);
      method = 8;
    } else {
      comp = e.bytes;
    }
    if (comp.size() >= 0xFFFFFFFFull || e.bytes.size() >= 0xFFFFFFFFull) throw std::runtime_error("npz entry too large");
    uint32_t off = (uint32_t)out.size();
    auto hdr = [&](std::vector<char>& v, bool central) {
      wr32(v, central ? 0x02014b50 : 0x04034b50);
      if (central) wr16(v, 20);
      wr16(v, 20); wr16(v, 0); wr16(v, method); wr16(v, 0); wr16(v, 0x21);
      wr32(v, crc); wr32(v, (uint32_t)comp.size()); wr32(v, (uint32_t)e.bytes.size());
      wr16(v, (uint16_t)fname.size()); wr16(v, 0);
      if (central) { wr16(v, 0); wr16(v, 0); wr16(v, 0); wr32(v, 0); wr32(v, off); }
      v.insert(v.end(), fname.begin(), fname.end());
    };
    hdr(out, false);
    out.insert(out.end(), comp.begin(), comp.end());
    hdr(cd, true);
  }
  uint32_t cdoff = (uint32_t)out.size();
  out.insert(out.end(), cd.begin(), cd.end());
  wr32(out, 0x06054b50); wr16(out, 0); wr16(out, 0);
  wr16(out, (uint16_t)entries_.size()); wr16(out, (uint16_t)entries_.size());
  wr32(out, (uint32_t)cd.size()); wr32(out, cdoff); wr16(out, 0);
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot write " + path);
  f.write(out.data(), out.size());
}

void save_npy(const std::string& path, const std::string& descr, const std::vector<size_t>& shape, const char* p,
              size_t nbytes) {
  auto b = npy_bytes(descr, shape, p, nbytes);
  std::ofstream f(path, std::ios::binary);
  f.write(b.data(), b.size());
}

}  // namespace coast

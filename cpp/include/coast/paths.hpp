// Location of the project folder: $COAST_ROOT, else the folder above cpp/ found from the working directory.
#pragma once
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace coast {

inline std::string project_root() {
  if (const char* r = std::getenv("COAST_ROOT")) return r;
  namespace fs = std::filesystem;
  fs::path p = fs::current_path();
  for (int i = 0; i < 6; ++i) {
    if (fs::exists(p / "cpp" / "CMakeLists.txt") && fs::exists(p / "projection")) return p.string();
    if (!p.has_parent_path() || p.parent_path() == p) break;
    p = p.parent_path();
  }
  throw std::runtime_error("project folder not found: run inside the repository or set COAST_ROOT");
}

inline void ensure_dir(const std::string& d) { std::filesystem::create_directories(d); }

}  // namespace coast

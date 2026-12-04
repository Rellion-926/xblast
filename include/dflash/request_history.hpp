#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

namespace dflash {

inline bool firstTokenBeforeDraft(bool default_enabled = false) {
  const char* value = std::getenv("XBLAST_FIRST_TOKEN_BEFORE_DRAFT");
  return value ? std::strcmp(value, "1") == 0 : default_enabled;
}

inline void publishFirstToken(int64_t token, std::chrono::steady_clock::time_point request_start) {
  const double ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - request_start).count();
  std::cout << "[first-token] token=" << token << " request_ms=" << ms << '\n' << std::flush;
}

inline size_t commonTokenPrefix(const std::vector<int64_t>& left,
                                const std::vector<int64_t>& right) {
  return std::mismatch(left.begin(), left.end(), right.begin(), right.end()).first - left.begin();
}

}

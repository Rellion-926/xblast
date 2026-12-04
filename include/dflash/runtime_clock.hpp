#pragma once

#include <chrono>

namespace dflash {

using Clock = std::chrono::steady_clock;

inline double elapsedMs(Clock::time_point start, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

}

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace dflash {

inline bool isEndToken(int64_t token) { return token == 151643 || token == 151645; }

inline size_t committedOutputCount(const std::vector<int64_t>& candidates, size_t accepted,
                                   size_t remaining, bool stop_at_eos) {
  const size_t count = std::min({candidates.size(), accepted, remaining});
  if (stop_at_eos) {
    for (size_t index = 0; index < count; ++index)
      if (isEndToken(candidates[index])) return index + 1;
  }
  return count;
}

}

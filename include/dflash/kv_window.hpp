#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace dflash {

struct KvCommitSegment {
  int src_row = 0;
  int dst_row = 0;
  int count = 0;
};

struct KvCommitPlan {
  std::array<KvCommitSegment, 2> segments{};
  int segment_count = 0;
  int appended_count = 0;
  int evicted_count = 0;
  int next_valid_tokens = 0;
  int next_write_cursor = 0;
  int64_t next_origin = 0;
  int64_t next_committed_end = 0;
  bool wraps = false;
};

inline size_t copyKvRows(void* destination, const void* source, size_t row_bytes,
                         const KvCommitPlan& plan) {
  auto* destination_bytes = static_cast<uint8_t*>(destination);
  const auto* source_bytes = static_cast<const uint8_t*>(source);
  size_t copied = 0;
  for (int index = 0; index < plan.segment_count; ++index) {
    const auto& segment = plan.segments[index];
    const size_t bytes = segment.count * row_bytes;
    std::memcpy(destination_bytes + segment.dst_row * row_bytes,
                source_bytes + segment.src_row * row_bytes, bytes);
    copied += bytes;
  }
  return copied;
}

class KvWindowState {
 public:
  explicit KvWindowState(int capacity = 0);

  void configure(int capacity);
  void reset(int64_t new_origin = 0);
  void adoptLinearPrefix(int valid_tokens, int64_t origin = 0);
  KvCommitPlan planAppend(int count) const;
  void apply(const KvCommitPlan& plan);

  bool physicalSlotValid(int slot) const;
  bool valid(std::string* reason = nullptr) const;

  int capacity() const { return capacity_; }
  int validTokens() const { return valid_tokens_; }
  int writeCursor() const { return write_cursor_; }
  int64_t origin() const { return origin_; }
  int64_t committedEnd() const { return committed_end_; }
  uint64_t generation() const { return generation_; }
  uint64_t wrapCount() const { return wrap_count_; }
  uint64_t evictedTokens() const { return evicted_tokens_; }

 private:
  int capacity_ = 0;
  int valid_tokens_ = 0;
  int write_cursor_ = 0;
  int64_t origin_ = 0;
  int64_t committed_end_ = 0;
  uint64_t generation_ = 0;
  uint64_t wrap_count_ = 0;
  uint64_t evicted_tokens_ = 0;
};

}  // namespace dflash

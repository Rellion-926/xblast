#include "dflash/kv_window.hpp"

#include <algorithm>
#include <stdexcept>

namespace dflash {

KvWindowState::KvWindowState(int capacity) {
  if (capacity > 0) configure(capacity);
}

void KvWindowState::configure(int capacity) {
  if (capacity <= 0) throw std::invalid_argument("KV window capacity must be positive");
  capacity_ = capacity;
  reset();
}

void KvWindowState::reset(int64_t new_origin) {
  if (capacity_ <= 0) throw std::logic_error("KV window is not configured");
  valid_tokens_ = 0;
  write_cursor_ = 0;
  origin_ = new_origin;
  committed_end_ = new_origin;
  wrap_count_ = 0;
  evicted_tokens_ = 0;
  ++generation_;
}

void KvWindowState::adoptLinearPrefix(int valid_tokens, int64_t origin) {
  if (capacity_ <= 0) throw std::logic_error("KV window is not configured");
  if (valid_tokens < 0 || valid_tokens > capacity_) {
    throw std::invalid_argument("linear KV prefix length is outside window capacity");
  }
  valid_tokens_ = valid_tokens;
  write_cursor_ = valid_tokens == capacity_ ? 0 : valid_tokens;
  origin_ = origin;
  committed_end_ = origin + valid_tokens;
  wrap_count_ = 0;
  evicted_tokens_ = 0;
  ++generation_;
}

KvCommitPlan KvWindowState::planAppend(int count) const {
  std::string reason;
  if (!valid(&reason)) throw std::logic_error("invalid KV window before append: " + reason);
  if (count < 0 || count > capacity_) {
    throw std::invalid_argument("KV append count is outside window capacity");
  }

  KvCommitPlan plan;
  plan.appended_count = count;
  plan.next_valid_tokens = valid_tokens_;
  plan.next_write_cursor = write_cursor_;
  plan.next_origin = origin_;
  plan.next_committed_end = committed_end_;
  if (count == 0) return plan;

  const int first_count = std::min(count, capacity_ - write_cursor_);
  plan.segments[0] = KvCommitSegment{0, write_cursor_, first_count};
  plan.segment_count = 1;
  const int second_count = count - first_count;
  if (second_count > 0) {
    plan.segments[1] = KvCommitSegment{first_count, 0, second_count};
    plan.segment_count = 2;
    plan.wraps = true;
  }

  plan.evicted_count = std::max(0, valid_tokens_ + count - capacity_);
  plan.next_valid_tokens = std::min(capacity_, valid_tokens_ + count);
  plan.next_write_cursor = (write_cursor_ + count) % capacity_;
  plan.next_origin = origin_ + plan.evicted_count;
  plan.next_committed_end = committed_end_ + count;
  if (plan.next_write_cursor < write_cursor_) plan.wraps = true;
  return plan;
}

void KvWindowState::apply(const KvCommitPlan& plan) {
  const KvCommitPlan expected = planAppend(plan.appended_count);
  if (plan.segment_count != expected.segment_count ||
      plan.evicted_count != expected.evicted_count ||
      plan.next_valid_tokens != expected.next_valid_tokens ||
      plan.next_write_cursor != expected.next_write_cursor ||
      plan.next_origin != expected.next_origin ||
      plan.next_committed_end != expected.next_committed_end) {
    throw std::logic_error("KV commit plan does not match current window state");
  }
  for (int i = 0; i < expected.segment_count; ++i) {
    const auto& actual_segment = plan.segments[static_cast<size_t>(i)];
    const auto& expected_segment = expected.segments[static_cast<size_t>(i)];
    if (actual_segment.src_row != expected_segment.src_row ||
        actual_segment.dst_row != expected_segment.dst_row ||
        actual_segment.count != expected_segment.count) {
      throw std::logic_error("KV commit segment does not match current window state");
    }
  }

  valid_tokens_ = plan.next_valid_tokens;
  write_cursor_ = plan.next_write_cursor;
  origin_ = plan.next_origin;
  committed_end_ = plan.next_committed_end;
  if (plan.wraps) ++wrap_count_;
  evicted_tokens_ += static_cast<uint64_t>(plan.evicted_count);

  std::string reason;
  if (!valid(&reason)) throw std::logic_error("invalid KV window after append: " + reason);
}

bool KvWindowState::physicalSlotValid(int slot) const {
  if (slot < 0 || slot >= capacity_) return false;
  if (valid_tokens_ == capacity_) return true;
  return slot < valid_tokens_;
}

bool KvWindowState::valid(std::string* reason) const {
  auto fail = [&](const char* message) {
    if (reason) *reason = message;
    return false;
  };
  if (capacity_ <= 0) return fail("capacity is not positive");
  if (valid_tokens_ < 0 || valid_tokens_ > capacity_) return fail("valid token count is out of range");
  if (write_cursor_ < 0 || write_cursor_ >= capacity_) return fail("write cursor is out of range");
  if (committed_end_ < origin_) return fail("committed end precedes origin");
  if (committed_end_ - origin_ != valid_tokens_) return fail("absolute range does not match valid token count");
  if (valid_tokens_ < capacity_ && write_cursor_ != valid_tokens_) {
    return fail("non-full window is not a linear physical prefix");
  }
  return true;
}

}  // namespace dflash

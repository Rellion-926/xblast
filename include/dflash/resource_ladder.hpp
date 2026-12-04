#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>

namespace dflash {

struct MemoryObservation {
  std::optional<uint64_t> available_mib;
  uint64_t sequence = 0;
};

enum class ResourceAction { None, EvictCaches, ReleaseCold, ReleaseDraft, NarrowTarget, RestoreWide, RestoreDraft, ResumeCaching };

struct ResourcePolicy {
  uint64_t low_dwell_ms = 0;
  uint64_t narrow_dwell_ms = 0;
  uint64_t narrow_remaining_tokens = 0;
  uint64_t emergency_deficit_mib = 0;
  uint64_t draft_load_mib = 0;
  uint64_t wide_load_mib = 0;
  uint64_t prefill_load_mib = 0;
  bool draft_only = false;
};

inline const char* resourceActionName(ResourceAction action) {
  switch (action) {
    case ResourceAction::EvictCaches: return "evict-caches";
    case ResourceAction::ReleaseCold: return "release-cold";
    case ResourceAction::ReleaseDraft: return "release-draft";
    case ResourceAction::NarrowTarget: return "narrow-target";
    case ResourceAction::RestoreWide: return "restore-wide";
    case ResourceAction::RestoreDraft: return "restore-draft";
    case ResourceAction::ResumeCaching: return "resume-caching";
    default: return "none";
  }
}

class ResourceLadder {
 public:
  ResourceLadder(uint64_t low, uint64_t recover, uint64_t settle_ms = 150, uint64_t dwell_ms = 1000,
                 int max_level = 4, ResourcePolicy policy = {})
      : low_(low), recover_(recover), settle_ms_(settle_ms), dwell_ms_(dwell_ms), max_level_(max_level),
        policy_(policy) {
    if (!low || recover <= low || max_level < 0 || max_level > 4) throw std::invalid_argument("Invalid resource ladder settings");
  }

  int level() const { return level_; }
  ResourceAction pending() const { return pending_; }
  bool allowsDraft() const { return level_ < 3 && pending_ != ResourceAction::ReleaseDraft; }
  bool allowsCaches() const { return level_ == 0 && pending_ == ResourceAction::None; }
  bool coldReleaseRequired() const { return cold_released_; }
  void setPrefillNeededAt(uint64_t time_ms) { prefill_needed_at_ = time_ms; }
  bool admitsLoad(const MemoryObservation& observation, uint64_t peak_mib = 0) const {
    return !load_reserved_ && observation.available_mib && *observation.available_mib >= recover_ &&
           *observation.available_mib - low_ >= peak_mib;
  }
  bool reserveLoad(const MemoryObservation& observation, uint64_t peak_mib) {
    if (!admitsLoad(observation, peak_mib)) return false;
    load_reserved_ = true;
    reserved_mib_ = peak_mib;
    return true;
  }
  bool acceptsLoaded(const MemoryObservation& observation) const {
    return observation.available_mib && *observation.available_mib >= low_;
  }
  void finishLoad() { load_reserved_ = false; reserved_mib_ = 0; }
  bool loadReserved() const { return load_reserved_; }
  uint64_t reservedMiB() const { return reserved_mib_; }
  uint64_t draftLoadMiB() const { return policy_.draft_load_mib; }
  uint64_t prefillLoadMiB() const { return policy_.prefill_load_mib; }

  ResourceAction next(MemoryObservation observation, uint64_t now_ms,
                      uint64_t remaining_tokens = std::numeric_limits<uint64_t>::max()) {
    if (pending_ != ResourceAction::None || observation.sequence == sequence_) return ResourceAction::None;
    sequence_ = observation.sequence;
    if (!observation.available_mib) { stable_high_ = 0; low_since_.reset(); return ResourceAction::None; }
    const auto available = *observation.available_mib;
    const auto peak_mib = level_ == 4 ? policy_.wide_load_mib : level_ == 3 ? policy_.draft_load_mib : 0;
    stable_high_ = admitsLoad(observation, peak_mib) ? std::min(stable_high_ + 1, 3u) : 0;
    if (available >= low_) low_since_.reset();
    else if (!low_since_) low_since_ = now_ms;
    if (now_ms < ready_at_) return ResourceAction::None;
    if (available < low_ && level_ < max_level_ && !failed_) {
      const bool emergency = policy_.emergency_deficit_mib && low_ - available >= policy_.emergency_deficit_mib;
      const auto required = level_ == 3 ? policy_.narrow_dwell_ms : policy_.low_dwell_ms;
      if (!emergency && (now_ms - *low_since_ < required ||
          (level_ == 3 && remaining_tokens < policy_.narrow_remaining_tokens))) return ResourceAction::None;
      static constexpr ResourceAction descent[] = {ResourceAction::EvictCaches, ResourceAction::ReleaseCold,
          ResourceAction::ReleaseDraft, ResourceAction::NarrowTarget};
      if (policy_.draft_only && level_ >= 3) return ResourceAction::None;
      pending_ = policy_.draft_only || (level_ == 1 && now_ms >= prefill_needed_at_)
          ? ResourceAction::ReleaseDraft : descent[level_];
    } else if (stable_high_ >= 3 && now_ms >= recover_after_) {
      failed_ = false;
      if (level_ == 4) pending_ = ResourceAction::RestoreWide;
      else if (level_ == 3) pending_ = ResourceAction::RestoreDraft;
      else if (level_ > 0) pending_ = ResourceAction::ResumeCaching;
    }
    return pending_;
  }

  void complete(bool success, uint64_t now_ms) {
    if (pending_ == ResourceAction::None) throw std::logic_error("No resource action to complete");
    if (success) {
      switch (pending_) {
        case ResourceAction::EvictCaches: level_ = 1; break;
        case ResourceAction::ReleaseCold: level_ = 2; cold_released_ = true; break;
        case ResourceAction::ReleaseDraft: level_ = 3; break;
        case ResourceAction::NarrowTarget: level_ = 4; break;
        case ResourceAction::RestoreWide: level_ = 3; break;
        case ResourceAction::RestoreDraft: level_ = policy_.draft_only ? 0 : cold_released_ ? 2 : 1; break;
        case ResourceAction::ResumeCaching: level_ = 0; cold_released_ = false; break;
        default: break;
      }
    } else failed_ = true;
    pending_ = ResourceAction::None;
    finishLoad();
    stable_high_ = 0;
    low_since_.reset();
    ready_at_ = now_ms + settle_ms_;
    recover_after_ = now_ms + dwell_ms_;
  }

 private:
  uint64_t low_, recover_, settle_ms_, dwell_ms_;
  uint64_t sequence_ = 0, ready_at_ = 0, recover_after_ = 0;
  unsigned stable_high_ = 0;
  int level_ = 0;
  bool cold_released_ = false;
  uint64_t prefill_needed_at_ = std::numeric_limits<uint64_t>::max();
  bool failed_ = false;
  bool load_reserved_ = false;
  uint64_t reserved_mib_ = 0;
  int max_level_ = 4;
  ResourceAction pending_ = ResourceAction::None;
  ResourcePolicy policy_;
  std::optional<uint64_t> low_since_;
};

}

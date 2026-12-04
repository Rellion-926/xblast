#pragma once

#include <condition_variable>
#include <cstdint>
#include <fstream>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>
#include "dflash/resource_ladder.hpp"

namespace dflash {

ResourcePolicy resourcePolicyFromEnvironment();

void checkDraftBoundary(int64_t target_end, int64_t draft_end, int64_t input_offset);

template <typename Snapshot>
class SessionDraftState {
 public:
  void save(int64_t target_end, int64_t draft_end, int64_t input_offset, Snapshot snapshot) {
    checkDraftBoundary(target_end, draft_end, input_offset);
    target_end_ = target_end;
    snapshot_.emplace(std::move(snapshot));
  }

  const Snapshot& restoreAt(int64_t target_end) const {
    if (!snapshot_ || target_end != target_end_) throw std::logic_error("Incompatible Draft session boundary");
    return *snapshot_;
  }

  void clear() { snapshot_.reset(); }

 private:
  int64_t target_end_ = 0;
  std::optional<Snapshot> snapshot_;
};

struct ResourceDecision {
  bool keep_prefix = true;
  bool release_draft = false;
  bool target_only = false;
};

struct RequestStorage {
  bool release_draft = false;
  size_t prefix_bytes = 0;
  size_t session_snapshot_bytes = 0;
  size_t released_arena_bytes = 0;
};

class RequestResources {
 public:
  RequestResources();
  bool enabled() const { return low_mib_ != 0; }
  ResourceDecision begin(bool has_session, size_t prefix_bytes);
  void end(size_t prefix_bytes, size_t released_arena_bytes, size_t session_snapshot_bytes) const;

 private:
  std::optional<uint64_t> availableMiB();

  uint64_t low_mib_ = 0;
  uint64_t critical_mib_ = 0;
  uint64_t recover_mib_ = 0;
  bool under_pressure_ = false;
  bool critical_pressure_ = false;
  std::ifstream trace_;
  size_t request_ = 0;
};

class DecodeMemoryBudget {
 public:
  DecodeMemoryBudget();
  ~DecodeMemoryBudget();
  bool enabled() const { return low_mib_ != 0; }
  bool allowDraft();
  MemoryObservation observation();
  uint64_t lowMiB() const { return low_mib_; }
  uint64_t recoverMiB() const { return recover_mib_; }

 private:
  void sample();
  uint64_t low_mib_ = 0;
  uint64_t recover_mib_ = 0;
  uint64_t sequence_ = 0;
  unsigned stable_ = 0;
  bool allowed_ = false;
  std::ifstream trace_;
  std::mutex mutex_;
  std::condition_variable wake_;
  std::optional<uint64_t> available_mib_;
  uint64_t sample_sequence_ = 0;
  bool stop_ = false;
  std::thread sampler_;
};

}  // namespace dflash

#pragma once

#include <chrono>
#include <iostream>
#include <memory>
#include <vector>

#include "dflash/request_resources.hpp"
#include "dflash/resource_snapshot.hpp"

namespace dflash {

class DecodeResourceAdapter {
 public:
  explicit DecodeResourceAdapter(int max_level = 4) {
    if (budget_.enabled()) ladder_ = std::make_unique<ResourceLadder>(budget_.lowMiB(), budget_.recoverMiB(),
                                                                      150, 1000, max_level, resourcePolicyFromEnvironment());
  }
  void setPrefillNeeded(bool needed) {
    if (ladder_) ladder_->setPrefillNeededAt(needed ? 0 : std::numeric_limits<uint64_t>::max());
  }
  bool enabled() const { return bool(ladder_); }
  int level() const { return ladder_ ? ladder_->level() : 0; }
  bool allowsCaches() const { return !ladder_ || ladder_->allowsCaches(); }
  bool allowsDraft() const { return !ladder_ || ladder_->allowsDraft(); }
  bool loadAllowed(bool prefill = false) {
    return !ladder_ || ladder_->admitsLoad(budget_.observation(),
        prefill ? ladder_->prefillLoadMiB() : ladder_->draftLoadMiB());
  }
  bool reserveDraftLoad() {
    return !ladder_ || ladder_->reserveLoad(budget_.observation(), ladder_->draftLoadMiB());
  }
  bool acceptsLoaded() {
    if (!ladder_) return true;
    const auto observation = budget_.observation();
    const bool accepted = ladder_->acceptsLoaded(observation);
    std::cout << "[resource-load] available_mib=" << observation.available_mib.value_or(0)
              << " reserved_mib=" << ladder_->reservedMiB() << " accepted=" << accepted << '\n';
    return accepted;
  }
  ResourceAction pending() const { return ladder_ ? ladder_->pending() : ResourceAction::None; }

  ResourceAction next(size_t generated, size_t remaining) {
    if (!ladder_) return ResourceAction::None;
    const auto observation = budget_.observation();
    const auto action = ladder_->next(observation, nowMs(), remaining);
    if (action != ResourceAction::None) {
      std::cout << "[resource-ladder] action=" << resourceActionName(action) << " status=started generated="
                << generated << " available_mib=" << observation.available_mib.value_or(0) << '\n';
    }
    return action;
  }
  void complete(bool success, size_t generated, size_t width) {
    const auto action = pending();
    ladder_->complete(success, nowMs());
    std::cout << "[resource-ladder] action=" << resourceActionName(action)
              << " status=" << (success ? "completed" : "failed") << " level=" << level()
              << " generated=" << generated << " physical_width=" << width << '\n';
    resourceSnapshot(resourceActionName(action));
  }

 private:
  static uint64_t nowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  DecodeMemoryBudget budget_;
  std::unique_ptr<ResourceLadder> ladder_;
};

template<class State>
class DraftReplayRows {
 public:
  explicit DraftReplayRows(size_t row_bytes) : row_bytes_(row_bytes) {}
  void reset() { state_.reset(); tokens_.clear(); features_.clear(); overflow_ = false; }
  size_t rows() const { return tokens_.size(); }
  void save(State state) {
    state_.emplace(std::move(state));
    tokens_.clear();
    features_.clear();
    overflow_ = false;
  }
  void append(int64_t token, const uint8_t* feature) {
    if (overflow_) return;
    if (tokens_.size() == 512) {
      overflow_ = true;
      return;
    }
    tokens_.push_back(token);
    features_.insert(features_.end(), feature, feature + row_bytes_);
  }
  bool usable() const { return !overflow_; }
  template<class Restore, class Fill>
  void replay(Restore restore, Fill fill) const {
    if (!usable()) throw std::logic_error("Draft replay history exceeded its bound");
    if (state_) restore(*state_);
    for (size_t row = 0; row < tokens_.size(); ++row) {
      fill(tokens_[row], features_.data() + row * row_bytes_);
    }
  }

 private:
  size_t row_bytes_;
  std::optional<State> state_;
  std::vector<int64_t> tokens_;
  std::vector<uint8_t> features_;
  bool overflow_ = false;
};

}

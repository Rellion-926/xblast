#pragma once

#include <memory>

#include "dflash/persistent_arena.hpp"

namespace dflash {

class RequestArenas {
 public:
  RequestArenas(QnnRuntime& prefill_runtime, QnnRuntime* verify_runtime,
                QnnRuntime* draft_runtime, ArenaBackend backend)
      : prefill_(std::make_unique<PersistentStateArena>(prefill_runtime, backend)) {
    if (verify_runtime) {
      if (verify_runtime == &prefill_runtime) {
        verify_ = prefill_.get();
      } else {
        verify_owned_ = std::make_unique<PersistentStateArena>(*verify_runtime, backend);
        verify_ = verify_owned_.get();
      }
    }
    if (draft_runtime) {
      draft_ = std::make_unique<PersistentStateArena>(*draft_runtime, backend);
    }
  }

  const std::unique_ptr<PersistentStateArena>& prefill() const { return prefill_; }
  PersistentStateArena* verify() const { return verify_; }
  const std::unique_ptr<PersistentStateArena>& draft() const { return draft_; }

  void resetRequest() {
    prefill_->resetRequest();
    if (verify_ && verify_ != prefill_.get()) verify_->resetRequest();
    if (draft_) draft_->resetRequest();
  }

  bool validateGuards() {
    bool valid = prefill_->validateGuards();
    if (verify_ && verify_ != prefill_.get()) {
      valid = verify_->validateGuards() && valid;
    }
    if (draft_) valid = draft_->validateGuards() && valid;
    return valid;
  }

 private:
  std::unique_ptr<PersistentStateArena> prefill_;
  std::unique_ptr<PersistentStateArena> verify_owned_;
  PersistentStateArena* verify_ = nullptr;
  std::unique_ptr<PersistentStateArena> draft_;
};

}

#pragma once

#include <future>
#include <memory>
#include <optional>
#include <stdexcept>

namespace dflash {

template <class PreparedDraft>
class DraftLifecycle {
 public:
  bool busy() const { return release_completed_ || release_.valid() || load_.valid(); }

  template <class Resource>
  void release(std::unique_ptr<Resource> owner) {
    if (busy()) throw std::logic_error("Draft worker already has a pending operation");
    auto slot = std::make_shared<std::unique_ptr<Resource>>(std::move(owner));
    try {
      release_ = std::async(std::launch::async, [slot] { slot->reset(); });
    } catch (const std::system_error&) {
      slot->reset();
      release_completed_ = true;
    }
  }

  bool finishRelease() {
    if (release_completed_) { release_completed_ = false; return true; }
    if (!release_.valid()) return false;
    if (release_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
    release_.get();
    return true;
  }

  template <class Factory>
  void load(Factory factory) {
    if (busy()) throw std::logic_error("Draft worker already has a pending operation");
    load_ = std::async(std::launch::async, std::move(factory));
  }

  std::optional<PreparedDraft> takeReady() {
    if (!load_.valid() || load_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
      return std::nullopt;
    }
    return load_.get();
  }

 private:
  bool release_completed_ = false;
  std::future<void> release_;
  std::future<PreparedDraft> load_;
};

}  // namespace dflash

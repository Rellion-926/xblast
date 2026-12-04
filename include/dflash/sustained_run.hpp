#pragma once

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <string>
#include <thread>
#include <time.h>
#include <unistd.h>

namespace sustained {

inline double nowMs() {
  timespec stamp{};
  clock_gettime(CLOCK_MONOTONIC, &stamp);
  return stamp.tv_sec * 1000.0 + stamp.tv_nsec / 1000000.0;
}

class Run {
 public:
  Run() {
    const char* seconds = std::getenv("XBLAST_SUSTAINED_SECONDS");
    enabled_ = seconds != nullptr;
    if (enabled_) std::cout << std::fixed << std::setprecision(3);
    duration_ms_ = enabled_ ? std::stod(seconds) * 1000 : 0;
    const char* directory = std::getenv("XBLAST_SUSTAINED_DIR");
    directory_ = directory ? directory : "";
    token_events_ = std::getenv("XBLAST_SUSTAINED_NO_TOKENS") == nullptr;
  }

  bool next() {
    if (!enabled_) return true;
    if (!warmed_ && std::getenv("XBLAST_SUSTAINED_WARMUP")) {
      warmed_ = true;
      emitted_ = 0;
      std::cout << "[sustained] event=warmup mono_ms=" << nowMs() << std::endl;
      return true;
    }
    if (!started_) {
      std::cout << "[sustained] event=ready mono_ms=" << nowMs() << std::endl;
      if (!directory_.empty()) {
        std::ofstream(directory_ + "/ready") << getpid() << '\n';
        const double wait_start = nowMs();
        while (access((directory_ + "/go").c_str(), F_OK) != 0) {
          if (access((directory_ + "/stop").c_str(), F_OK) == 0 || nowMs() - wait_start > 3600000) return false;
          std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
      }
      start_ms_ = nowMs();
      started_ = true;
      std::cout << "[sustained] event=start mono_ms=" << start_ms_
                << " deadline_ms=" << start_ms_ + duration_ms_ << std::endl;
    }
    if (nowMs() >= start_ms_ + duration_ms_ ||
        (!directory_.empty() && access((directory_ + "/stop").c_str(), F_OK) == 0)) return false;
    ++request_;
    emitted_ = 0;
    std::cout << "[sustained] event=request request=" << request_ << " mono_ms=" << nowMs() << std::endl;
    return true;
  }

  void tokens(size_t count) {
    if (!enabled_ || count <= emitted_) return;
    const size_t added = count - emitted_;
    emitted_ = count;
    if (token_events_) std::cout << "[sustained-token] request=" << request_
                                << " generated=" << count << " count=" << added
                                << " mono_ms=" << nowMs() << '\n';
  }

  void finish() {
    if (!enabled_ || !started_) return;
    std::cout << "[sustained] event=drained mono_ms=" << nowMs()
              << " requests=" << request_ << " deadline_ms=" << start_ms_ + duration_ms_ << std::endl;
    if (!directory_.empty()) std::ofstream(directory_ + "/drained") << nowMs() << '\n';
    const char* idle = std::getenv("XBLAST_SUSTAINED_IDLE_AFTER");
    if (idle) std::this_thread::sleep_for(std::chrono::seconds(std::stoi(idle)));
  }

 private:
  bool enabled_ = false, started_ = false, token_events_ = true, warmed_ = false;
  double duration_ms_ = 0, start_ms_ = 0;
  size_t request_ = 0, emitted_ = 0;
  std::string directory_;
};

inline Run& instance() {
  static Run run;
  return run;
}

}

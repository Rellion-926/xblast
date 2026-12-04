#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <unordered_map>

#include "dflash/qnn_runtime.hpp"

namespace dflash {

enum class ArenaBackend {
  kRegisteredSlots,
  kRawRpcmemSlab,
};

struct ArenaStats {
  size_t buffer_sets = 0;
  size_t acquire_hits = 0;
  size_t acquire_misses = 0;
  size_t allocation_count = 0;
  size_t registration_count = 0;
  size_t payload_bytes = 0;
  size_t backing_bytes = 0;
  size_t reset_count = 0;
  size_t reset_zero_bytes = 0;
  size_t guard_failures = 0;
};

class PersistentStateArena {
 public:
  PersistentStateArena(QnnRuntime& runtime, ArenaBackend backend);

  std::shared_ptr<GraphBufferSet> acquire(const std::string& session_key,
                                          const std::string& graph_name);
  void resetRequest();
  bool validateGuards();
  void clear() { sets_.clear(); stats_ = {}; }

  ArenaBackend backend() const { return backend_; }
  const ArenaStats& stats() const { return stats_; }
  const std::string& fallbackReason() const { return fallback_reason_; }
  const char* backendName() const;

 private:
  QnnRuntime* runtime_ = nullptr;
  ArenaBackend backend_ = ArenaBackend::kRegisteredSlots;
  std::unordered_map<std::string, std::shared_ptr<GraphBufferSet>> sets_;
  ArenaStats stats_;
  std::string fallback_reason_;
  bool clear_on_reset_ = false;
};

ArenaBackend arenaBackendFromEnvironment();

struct GraphResources {
  GraphResources(bool release_on_destroy, ArenaBackend backend, const QnnRuntime* backend_owner = nullptr)
      : runtime(release_on_destroy, backend_owner), arena(runtime, backend) {}
  GraphResources(const GraphResources&) = delete;
  GraphResources& operator=(const GraphResources&) = delete;

  QnnRuntime runtime;
  PersistentStateArena arena;
};

}  // namespace dflash

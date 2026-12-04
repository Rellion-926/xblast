#include "dflash/persistent_arena.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace dflash {

PersistentStateArena::PersistentStateArena(QnnRuntime& runtime, ArenaBackend backend)
    : runtime_(&runtime), backend_(backend) {
  const char* clear = std::getenv("DFLASH_ARENA_CLEAR_ON_RESET");
  clear_on_reset_ = clear && std::string(clear) == "1";
}

std::shared_ptr<GraphBufferSet> PersistentStateArena::acquire(const std::string& session_key,
                                                               const std::string& graph_name) {
  const std::string key = session_key + "\n" + graph_name;
  const auto found = sets_.find(key);
  if (found != sets_.end()) {
    ++stats_.acquire_hits;
    return found->second;
  }

  ++stats_.acquire_misses;
  BufferAllocationMode mode = backend_ == ArenaBackend::kRawRpcmemSlab
                                  ? BufferAllocationMode::kRawRpcmemSlab
                                  : BufferAllocationMode::kRegisteredSlots;
  std::shared_ptr<GraphBufferSet> set;
  try {
    set = std::make_shared<GraphBufferSet>(runtime_->makeBufferSet(graph_name, mode));
  } catch (const std::exception& error) {
    if (backend_ != ArenaBackend::kRawRpcmemSlab) throw;
    fallback_reason_ = error.what();
    backend_ = ArenaBackend::kRegisteredSlots;
    std::cerr << "[arena] raw slab unavailable; falling back to registered slots: "
              << fallback_reason_ << "\n";
    set = std::make_shared<GraphBufferSet>(
        runtime_->makeBufferSet(graph_name, BufferAllocationMode::kRegisteredSlots));
  }

  ++stats_.buffer_sets;
  stats_.allocation_count += set->allocation_count;
  stats_.registration_count += set->registration_count;
  stats_.payload_bytes += set->payload_bytes;
  stats_.backing_bytes += set->backing_bytes;
  sets_.emplace(key, set);
  return set;
}

void PersistentStateArena::resetRequest() {
  for (auto& item : sets_) {
    auto& set = *item.second;
    if (clear_on_reset_) {
      for (auto& buffer : set.inputs) {
        std::fill(buffer.host.begin(), buffer.host.end(), 0);
        stats_.reset_zero_bytes += buffer.host.size();
      }
      for (auto& buffer : set.outputs) {
        std::fill(buffer.host.begin(), buffer.host.end(), 0);
        stats_.reset_zero_bytes += buffer.host.size();
      }
    }
    for (const auto& guard : set.guards) {
      if (guard.data) std::fill(guard.data, guard.data + guard.size, guard.value);
    }
  }
  ++stats_.reset_count;
}

bool PersistentStateArena::validateGuards() {
  bool valid = true;
  for (const auto& item : sets_) {
    if (!item.second->validateGuards()) {
      valid = false;
      ++stats_.guard_failures;
    }
  }
  return valid;
}

const char* PersistentStateArena::backendName() const {
  return backend_ == ArenaBackend::kRawRpcmemSlab ? "raw-rpcmem-slab" : "registered-slots";
}

ArenaBackend arenaBackendFromEnvironment() {
  const char* value = std::getenv("DFLASH_ARENA_BACKEND");
  if (value && std::string(value) == "slab") return ArenaBackend::kRawRpcmemSlab;
  return ArenaBackend::kRegisteredSlots;
}

}  // namespace dflash

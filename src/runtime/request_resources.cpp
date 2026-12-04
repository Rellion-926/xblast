#include "dflash/request_resources.hpp"

#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

namespace dflash {
namespace {

uint64_t readMiB(const char* name, uint64_t default_value) {
  const auto* env = std::getenv(name);
  if (!env) return default_value;
  uint64_t value = 0;
  const auto* end = env + std::strlen(env);
  const auto result = std::from_chars(env, end, value);
  if (result.ec != std::errc{} || result.ptr != end) throw std::invalid_argument(name);
  return value;
}

std::optional<uint64_t> readMemAvailable() {
  std::ifstream meminfo("/proc/meminfo");
  std::string line;
  while (std::getline(meminfo, line)) {
    constexpr char key[] = "MemAvailable:";
    if (line.compare(0, sizeof(key) - 1, key) != 0) continue;
    const auto number = line.find_first_not_of(" \t", sizeof(key) - 1);
    if (number == std::string::npos) break;
    uint64_t available = 0;
    const auto result = std::from_chars(line.data() + number, line.data() + line.size(), available);
    if (result.ec == std::errc{}) return available / 1024;
    break;
  }
  return std::nullopt;
}

uint64_t parseSample(const std::string& value) {
  uint64_t available = 0;
  const auto result = std::from_chars(value.data(), value.data() + value.size(), available);
  if (result.ec != std::errc{} || result.ptr != value.data() + value.size()) {
    throw std::runtime_error("Invalid memory pressure trace sample");
  }
  return available;
}

}  // namespace

ResourcePolicy resourcePolicyFromEnvironment() {
  return {readMiB("XBLAST_RESOURCE_LOW_DWELL_MS", 0),
          readMiB("XBLAST_RESOURCE_NARROW_DWELL_MS", 0),
          readMiB("XBLAST_RESOURCE_NARROW_MIN_TOKENS", 0),
          readMiB("XBLAST_RESOURCE_EMERGENCY_DEFICIT_MIB", 0),
          readMiB("XBLAST_RESOURCE_DRAFT_LOAD_MIB", 0),
          readMiB("XBLAST_RESOURCE_WIDE_LOAD_MIB", 0),
          readMiB("XBLAST_RESOURCE_PREFILL_LOAD_MIB", 0),
          readMiB("XBLAST_RESOURCE_DRAFT_ONLY", 0) != 0};
}

void checkDraftBoundary(int64_t target_end, int64_t draft_end, int64_t input_offset) {
  if (target_end < input_offset || draft_end != target_end - input_offset)
    throw std::logic_error("Target and Draft session boundaries differ");
}

RequestResources::RequestResources()
    : low_mib_(readMiB("XBLAST_MEMORY_LOW_MIB", 0)),
      critical_mib_(readMiB("XBLAST_MEMORY_CRITICAL_MIB", low_mib_ / 2)),
      recover_mib_(readMiB("XBLAST_MEMORY_RECOVER_MIB", low_mib_ + 128)) {
  if (!enabled()) return;
  if (critical_mib_ >= low_mib_ || recover_mib_ <= low_mib_)
    throw std::invalid_argument("Memory watermarks must satisfy critical < low < recover");
  if (const char* path = std::getenv("XBLAST_MEMORY_TRACE")) {
    trace_.open(path);
    if (!trace_) throw std::runtime_error("Cannot open memory pressure trace");
  }
}

std::optional<uint64_t> RequestResources::availableMiB() {
  if (trace_.is_open()) {
    std::string value;
    if (!(trace_ >> value)) throw std::runtime_error("Memory pressure trace ended early");
    return parseSample(value);
  }
  return readMemAvailable();
}

ResourceDecision RequestResources::begin(bool has_session, size_t prefix_bytes) {
  if (!enabled()) return {};
  ++request_;
  const auto available = availableMiB();
  if (available) {
    under_pressure_ = *available < (under_pressure_ ? recover_mib_ : low_mib_);
    critical_pressure_ = *available < (critical_pressure_ ? low_mib_ : critical_mib_);
  }
  const bool target_only = critical_pressure_ && !has_session;
  std::cout << "[resources] request=" << request_ << " available_mib=";
  if (available) std::cout << *available;
  else std::cout << "unknown";
  std::cout << " source=" << (trace_.is_open() ? "trace" : "meminfo")
            << " pressure=" << under_pressure_ << " critical=" << critical_pressure_
            << " prefix_evict_bytes=" << (under_pressure_ ? prefix_bytes : 0)
            << " draft=" << (target_only ? "target-only" : under_pressure_ ? "release-after-request" : "resident")
            << '\n';
  return {!under_pressure_, under_pressure_, target_only};
}

void RequestResources::end(size_t prefix_bytes, size_t released_arena_bytes, size_t session_snapshot_bytes) const {
  if (!enabled()) return;
  std::cout << "[resources-end] request=" << request_ << " prefix_bytes=" << prefix_bytes
            << " released_draft_arena_bytes=" << released_arena_bytes
            << " session_snapshot_bytes=" << session_snapshot_bytes << '\n';
}

DecodeMemoryBudget::DecodeMemoryBudget()
    : low_mib_(readMiB("XBLAST_DECODE_MEMORY_LOW_MIB", 0)),
      recover_mib_(readMiB("XBLAST_DECODE_MEMORY_RECOVER_MIB", low_mib_ + 384)) {
  if (!enabled()) return;
  if (recover_mib_ <= low_mib_) throw std::invalid_argument("Decode recover watermark must exceed low");
  if (const char* path = std::getenv("XBLAST_DECODE_MEMORY_TRACE")) {
    trace_.open(path);
    if (!trace_) throw std::runtime_error("Cannot open decode memory trace");
  } else {
    sampler_ = std::thread([this] { sample(); });
  }
}

DecodeMemoryBudget::~DecodeMemoryBudget() {
  if (!sampler_.joinable()) return;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  wake_.notify_one();
  sampler_.join();
}

void DecodeMemoryBudget::sample() {
  std::unique_lock<std::mutex> lock(mutex_);
  while (!stop_) {
    lock.unlock();
    const auto available = readMemAvailable();
    lock.lock();
    available_mib_ = available;
    ++sample_sequence_;
    wake_.wait_for(lock, std::chrono::milliseconds(50), [this] { return stop_; });
  }
}

MemoryObservation DecodeMemoryBudget::observation() {
  if (trace_.is_open()) {
    std::string value;
    if (trace_ >> value) available_mib_ = parseSample(value);
    if (!available_mib_) throw std::runtime_error("Empty decode memory trace");
    return {available_mib_, ++sample_sequence_};
  }
  std::lock_guard<std::mutex> lock(mutex_);
  return {available_mib_, sample_sequence_};
}

bool DecodeMemoryBudget::allowDraft() {
  std::optional<uint64_t> available;
  if (trace_.is_open()) {
    std::string value;
    if (trace_ >> value) available_mib_ = parseSample(value);
    if (!available_mib_) throw std::runtime_error("Empty decode memory trace");
    available = available_mib_;
  } else {
    std::lock_guard<std::mutex> lock(mutex_);
    if (sequence_ == sample_sequence_) return allowed_;
    sequence_ = sample_sequence_;
    available = available_mib_;
  }
  if (!available) {
    stable_ = 0;
    return allowed_;
  }
  if (allowed_ && *available < low_mib_) {
    allowed_ = false;
    stable_ = 0;
    std::cout << "[decode-memory] allow_draft=0 available_mib=" << *available << '\n';
  } else if (!allowed_) {
    stable_ = *available >= recover_mib_ ? stable_ + 1 : 0;
    if (stable_ == 2) {
      allowed_ = true;
      std::cout << "[decode-memory] allow_draft=1 available_mib=" << *available << '\n';
    }
  }
  return allowed_;
}

}  // namespace dflash

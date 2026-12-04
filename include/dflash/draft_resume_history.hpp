#pragma once

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "dflash/draft_cache.hpp"
#include "dflash/state_workspace.hpp"

namespace dflash {

class DraftResumeHistory {
 public:
  DraftResumeHistory(bool enabled, int width, int context, size_t row_bytes)
      : width_(width), capacity_(context + width), row_bytes_(row_bytes),
        rows_(enabled ? size_t(capacity_) * row_bytes_ : 0),
        staging_(enabled ? size_t(width_) * row_bytes_ : 0) {}

  void capture(const TargetGraphSession& target, int64_t position, int count) {
    if (rows_.empty()) return;
    if (position != end_ || target.binding().extra_outputs.size() != 1) {
      throw std::logic_error("Draft resume requires contiguous Target features");
    }
    const auto& features = target.outputs().at(target.binding().extra_outputs.front());
    if (features.desc.dtype != QNN_DATATYPE_FLOAT_16 || size_t(count) * row_bytes_ > features.bytes()) {
      throw std::logic_error("Draft resume requires packed FP16 Target features");
    }
    for (int index = 0; index < count; ++index) {
      std::memcpy(row(position + index), features.host.data() + size_t(index) * row_bytes_, row_bytes_);
    }
    end_ += count;
  }

  void save(const DraftCacheState& cache) { snapshot_ = cache.snapshot(); }
  void beginAt(int64_t position, const DraftCacheState* cache = nullptr) {
    if (end_ || position < 0) throw std::logic_error("Invalid resume history initial boundary");
    begin_ = end_ = position;
    if (cache) save(*cache);
  }

  int64_t oldest() const { return std::max<int64_t>(begin_, end_ - capacity_); }
  int64_t end() const { return end_; }

  void copyRows(int64_t start, int count, std::vector<uint8_t>& destination) const {
    if (start < oldest() || count < 0 || count > width_ || start + count > end_) {
      throw std::logic_error("Draft recovery rows are no longer retained");
    }
    destination.resize(size_t(count) * row_bytes_);
    for (int index = 0; index < count; ++index) {
      const auto offset = size_t((start + index) % capacity_) * row_bytes_;
      std::memcpy(destination.data() + size_t(index) * row_bytes_, rows_.data() + offset, row_bytes_);
    }
  }

  void initializeRecovery(DraftCacheState& cache, int64_t position) {
    if (position != end_ || !cache.persistent) {
      throw std::logic_error("Draft recovery position or binding mismatch");
    }
    const int64_t origin = oldest();
    if (snapshot_.tokens && snapshot_.origin + snapshot_.tokens > origin) {
      cache.restore(snapshot_);
    } else {
      cache.reset(origin);
      for (size_t slot = 0; slot < cache.persistent_key.size(); ++slot) {
        std::fill_n(cache.persistent_key[slot], cache.context * cache.head_dim, uint16_t{0});
        std::fill_n(cache.persistent_value[slot], cache.context * cache.head_dim, uint16_t{0});
      }
    }
    snapshot_ = DraftCacheState::Snapshot();
  }

  void prepareTail(FeatureExchange& exchange, int64_t cursor, int64_t position) {
    if (position != end_ || cursor > position || position - cursor > width_) {
      throw std::logic_error("Draft recovery has not reached a legal pending tail");
    }
    exchange.adoptConsumedHistory(cursor);
    if (cursor < position) stage(exchange, cursor, int(position - cursor));
  }

  template <class Fill>
  int restore(DraftCacheState& cache, StateWorkspace& workspace, int64_t position, Fill fill) {
    if (position != end_ || workspace.features.end() != end_ || !cache.persistent) {
      throw std::logic_error("Draft resume position or binding mismatch");
    }
    initializeRecovery(cache, position);
    workspace.mask_ready = false;
    int64_t cursor = cache.origin + cache.tokens;
    workspace.exchange.adoptConsumedHistory(cursor);
    int calls = 0;
    while (position - cursor > width_) {
      const int count = std::min<int64_t>(width_, position - cursor - width_);
      stage(workspace.exchange, cursor, count);
      fill(cursor, count);
      cursor += count;
      ++calls;
    }
    if (cursor < position) stage(workspace.exchange, cursor, int(position - cursor));
    if (cursor != cache.origin + cache.tokens || cursor > position) {
      throw std::logic_error("Draft resume did not reach the committed feature boundary");
    }
    return calls;
  }

 private:
  uint8_t* row(int64_t position) { return rows_.data() + size_t(position % capacity_) * row_bytes_; }

  void stage(FeatureExchange& exchange, int64_t start, int count) {
    if (start < std::max<int64_t>(begin_, end_ - capacity_) || count > width_ || start + count > end_) {
      throw std::logic_error("Draft resume feature outside the retained window");
    }
    for (int index = 0; index < count; ++index) {
      std::memcpy(staging_.data() + size_t(index) * row_bytes_, row(start + index), row_bytes_);
    }
    exchange.replayVerifyRows(start, count, staging_.data());
  }

  int width_, capacity_;
  size_t row_bytes_;
  int64_t end_ = 0;
  int64_t begin_ = 0;
  DraftCacheState::Snapshot snapshot_;
  std::vector<uint8_t> rows_, staging_;
};

}  // namespace dflash

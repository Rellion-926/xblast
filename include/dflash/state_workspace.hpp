#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "dflash/runtime_session.hpp"
#include "dflash/feature_exchange.hpp"

namespace dflash {

class FeatureHistory {
 public:
  void reset(int width, size_t capacity, size_t reserve_rows) {
    width_ = width;
    capacity_ = capacity;
    end_ = 0;
    if (capacity_) storage_.resize(capacity_ * width_);
    else { storage_.clear(); storage_.reserve(reserve_rows * width_); }
  }
  int64_t end() const { return end_; }
  void advanceExternal(int count) { end_ += count; }
  int64_t begin() const { return capacity_ ? std::max<int64_t>(0, end_ - capacity_) : 0; }
  size_t allocatedBytes() const { return storage_.capacity() * sizeof(float); }
  bool bounded() const { return capacity_ != 0; }
  std::vector<float>& linear() { return storage_; }
  const std::vector<float>& linear() const { return storage_; }
  void updateLinearEnd() { end_ = storage_.size() / width_; }
  float* appendRow() {
    if (!capacity_) storage_.resize((end_ + 1) * width_);
    const size_t slot = capacity_ ? end_ % capacity_ : end_;
    ++end_;
    return storage_.data() + slot * width_;
  }
  const float* row(int64_t position) const {
    if (position < begin() || position >= end_) throw std::out_of_range("Feature row is outside retained window");
    return storage_.data() + (capacity_ ? position % capacity_ : position) * width_;
  }
 private:
  int width_ = 0;
  size_t capacity_ = 0;
  int64_t end_ = 0;
  std::vector<float> storage_;
};

struct PreparationProfile {
  double hidden_ms = 0, rope_ms = 0, mask_ms = 0, noise_ms = 0;
  size_t rope_rows_generated = 0, rope_rows_reused = 0;
  size_t mask_writes = 0, scale_writes = 0, hidden_write_bytes = 0;
  size_t hidden_zero_bytes = 0, hidden_staging_bytes = 0;
  size_t draft_reset_zero_bytes = 0;
};

struct StateWorkspace {
  bool optimize_inputs = false;
  bool bounded_features = false;
  bool reuse_requests = false;
  bool sessions_ready = false;
  bool scale_ready = false;
  bool mask_ready = false;
  bool hidden_slot_ready = false;
  size_t hidden_active_rows = 0;
  TargetGraphSession prefill, verify;
  DraftGraphSession draft;
  FeatureHistory features;
  FeatureExchange exchange;
  std::vector<TensorBuffer> prefill_key_views, prefill_value_views;
  PreparationProfile profile;
  std::vector<float> packed_hidden, noise, mask, last_mask, scale, rope;
  std::vector<float> sine_rows, cosine_rows;
  std::vector<int64_t> rope_tags;
  int rope_dim = 0;
  float theta = 0;

  void beginRequest() {
    profile = {};
    mask_ready = false;
    if (!reuse_requests) {
      scale_ready = false;
      hidden_slot_ready = false;
      hidden_active_rows = 0;
      features = FeatureHistory{};
      auto release = [](auto& buffer) { buffer.clear(); buffer.shrink_to_fit(); };
      release(rope_tags);
      release(sine_rows);
      release(cosine_rows);
      release(packed_hidden);
      release(noise);
      release(mask);
      release(last_mask);
      release(scale);
      release(rope);
    }
  }

  const float* ropeRow(int64_t position, bool sine, const DraftTensorGeometry& geometry) {
    constexpr size_t capacity = 256;
    if (position < 0) throw std::invalid_argument("Negative RoPE position");
    if (rope_tags.empty() || rope_dim != geometry.head_dim || theta != geometry.rope_theta) {
      rope_dim = geometry.head_dim;
      theta = geometry.rope_theta;
      rope_tags.assign(capacity, -1);
      sine_rows.resize(capacity * rope_dim);
      cosine_rows.resize(capacity * rope_dim);
    }
    const size_t slot = position % capacity;
    if (rope_tags[slot] != position) {
      auto sin_row = buildRopeForPositions(position, 1, rope_dim, true, theta);
      auto cos_row = buildRopeForPositions(position, 1, rope_dim, false, theta);
      std::copy(sin_row.begin(), sin_row.end(), sine_rows.begin() + slot * rope_dim);
      std::copy(cos_row.begin(), cos_row.end(), cosine_rows.begin() + slot * rope_dim);
      rope_tags[slot] = position;
      ++profile.rope_rows_generated;
    } else ++profile.rope_rows_reused;
    return (sine ? sine_rows.data() : cosine_rows.data()) + slot * rope_dim;
  }

  void fillRope(DraftGraphSession& session, int64_t start, int delta, const DraftTensorGeometry& geometry) {
    auto fill = [&](const std::vector<size_t>& indices, bool full) {
      const int rows = full ? geometry.cache_ar_len : geometry.block;
      rope.resize(static_cast<size_t>(rows) * geometry.head_dim);
      for (size_t tensor = 0; tensor < indices.size(); ++tensor) {
        for (int row = 0; row < rows; ++row) {
          const int64_t position = full && row < geometry.cache_delta ? start + row
              : start + delta + row - (full ? geometry.cache_delta : 0);
          const float* values = ropeRow(position, tensor == 0, geometry);
          std::copy_n(values, geometry.head_dim, rope.data() + row * geometry.head_dim);
        }
        fillFloatBuffer(session.inputs()[indices[tensor]], rope);
      }
    };
    fill(session.binding().full_rope_inputs, true);
    fill(session.binding().q_rope_inputs, false);
  }
};

}

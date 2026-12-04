#pragma once

#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "dflash/kv_window.hpp"

namespace dflash {

enum class KeyLayout {
  DimensionMajor,
  RowMajor,
};

struct AotModelConfig {
  int context_len = 1024;
  int max_cache_len = 1008;
  int max_ar_len = 16;
  int num_layers = 0;
  int num_heads = 0;
  int head_dim = 128;
  KeyLayout key_layout = KeyLayout::DimensionMajor;
  int fixed_cache_capacity = 0;
};

template <typename T>
class KvStorage {
 public:
  void assign(size_t n, T value) {
    if (external_) {
      const size_t fill_n = std::min(n, external_size_);
      std::fill(external_, external_ + fill_n, value);
      if (fill_n < external_size_) std::fill(external_ + fill_n, external_ + external_size_, T{});
      size_ = external_size_;
      return;
    }
    owned_.assign(n, value);
    size_ = owned_.size();
  }

  void bindExternal(T* ptr, size_t n, bool preserve_existing = true) {
    if (preserve_existing && ptr && n > 0) {
      const size_t bytes = std::min(n, size_) * sizeof(T);
      if (bytes > 0 && data()) std::memcpy(ptr, data(), bytes);
      if (n > size_) std::fill(ptr + size_, ptr + n, T{});
    }
    owned_.clear();
    owned_.shrink_to_fit();
    external_ = ptr;
    external_size_ = n;
    size_ = n;
  }

  void own(size_t count) {
    std::vector<T> replacement(count, T{});
    std::copy_n(data(), std::min(count, size_), replacement.data());
    owned_ = std::move(replacement);
    external_ = nullptr;
    external_size_ = 0;
    size_ = count;
  }

  T* data() { return external_ ? external_ : owned_.data(); }
  const T* data() const { return external_ ? external_ : owned_.data(); }
  size_t size() const { return size_; }
  bool aliases(const void* ptr) const { return ptr && data() == ptr; }

 private:
  std::vector<T> owned_;
  T* external_ = nullptr;
  size_t external_size_ = 0;
  size_t size_ = 0;
};

template <typename T>
struct KvLayerCache {
  KvStorage<T> key_in;
  KvStorage<T> key_out;
  KvStorage<T> value_in;
  KvStorage<T> value_out;
};

template <typename T>
class KvCacheManager {
 public:
  struct Snapshot {
    std::vector<std::vector<T>> keys, values;
    KvWindowState window;
    bool ring = false;
    int ar_len = 0;
    int compact_tokens = -1;
    int capacity = 0;
    size_t bytes = 0;
  };

  Snapshot snapshot(int compact_tokens = -1) const {
    Snapshot result;
    result.window = window_;
    result.ring = ring_enabled_;
    result.ar_len = cur_ar_len_;
    result.compact_tokens = compact_tokens;
    result.capacity = cacheCapacity();
    if (compact_tokens >= 0 && (ring_enabled_ || config_.key_layout != KeyLayout::DimensionMajor || compact_tokens > cacheCapacity())) {
      throw std::invalid_argument("Compact snapshot requires a linear dimension-major prefix");
    }
    for (const auto& layer : layers_) {
      if (compact_tokens < 0) {
        result.keys.emplace_back(layer.key_in.data(), layer.key_in.data() + layer.key_in.size());
        result.values.emplace_back(layer.value_in.data(), layer.value_in.data() + layer.value_in.size());
      } else {
        const size_t elements = size_t(config_.num_heads) * config_.head_dim * compact_tokens;
        result.keys.emplace_back(elements);
        result.values.emplace_back(elements);
        for (int lane = 0; lane < config_.num_heads * config_.head_dim; ++lane) {
          std::copy_n(layer.key_in.data() + size_t(lane) * cacheCapacity(), compact_tokens,
                      result.keys.back().data() + size_t(lane) * compact_tokens);
        }
        for (int head = 0; head < config_.num_heads; ++head) {
          std::copy_n(layer.value_in.data() + size_t(head) * cacheCapacity() * config_.head_dim,
                      size_t(compact_tokens) * config_.head_dim,
                      result.values.back().data() + size_t(head) * compact_tokens * config_.head_dim);
        }
      }
      result.bytes += (result.keys.back().size() + result.values.back().size()) * sizeof(T);
    }
    return result;
  }

  void restore(const Snapshot& saved, int prefix_rows = -1) {
    if (saved.keys.size() != layers_.size() || saved.values.size() != layers_.size()) {
      throw std::invalid_argument("KV snapshot layer mismatch");
    }
    if (prefix_rows >= 0 && (saved.compact_tokens < 0 || prefix_rows > saved.compact_tokens)) {
      throw std::invalid_argument("KV snapshot does not cover the requested prefix");
    }
    const int rows = prefix_rows < 0 ? saved.compact_tokens : prefix_rows;
    cur_ar_len_ = saved.ar_len;
    ring_enabled_ = saved.ring;
    window_ = saved.window;
    for (size_t layer = 0; layer < layers_.size(); ++layer) {
      if (saved.compact_tokens >= 0) {
        const size_t required = size_t(saved.capacity) * config_.num_heads * config_.head_dim;
        if (layers_[layer].key_in.size() < required) layers_[layer].key_in.own(required);
        if (layers_[layer].value_in.size() < required) layers_[layer].value_in.own(required);
        for (int lane = 0; lane < config_.num_heads * config_.head_dim; ++lane) {
          std::copy_n(saved.keys[layer].data() + size_t(lane) * saved.compact_tokens, rows,
                      layers_[layer].key_in.data() + size_t(lane) * saved.capacity);
        }
        for (int head = 0; head < config_.num_heads; ++head) {
          std::copy_n(saved.values[layer].data() + size_t(head) * saved.compact_tokens * config_.head_dim,
                      size_t(rows) * config_.head_dim,
                      layers_[layer].value_in.data() + size_t(head) * saved.capacity * config_.head_dim);
        }
        continue;
      }
      if (saved.keys[layer].size() != layers_[layer].key_in.size() ||
          saved.values[layer].size() != layers_[layer].value_in.size()) {
        layers_[layer].key_in.own(saved.keys[layer].size());
        layers_[layer].value_in.own(saved.values[layer].size());
      }
      std::copy(saved.keys[layer].begin(), saved.keys[layer].end(), layers_[layer].key_in.data());
      std::copy(saved.values[layer].begin(), saved.values[layer].end(), layers_[layer].value_in.data());
    }
  }

  struct SingleAppendUndo {
    std::vector<T> values;
    KvWindowState window;
    size_t shift_bytes = 0;
    size_t delta_bytes = 0;
    int slot = 0;
    bool full = false;
  };

  explicit KvCacheManager(AotModelConfig config);

  void init(int ar_len);
  size_t initBoundInputs(int ar_len);
  void rearrange(int ar_len_dst);
  // A width change must preserve physical KV strides, even for shared backing.
  // This bounded path does not discard or reconstruct evicted history.
  bool canExportUnwrappedPrefix(int rows) const {
    return rows >= 0 && rows <= cacheCapacity() &&
        (!ring_enabled_ || (window_.origin() == 0 && window_.committedEnd() == rows &&
                            window_.validTokens() == rows && window_.evictedTokens() == 0));
  }
  size_t importUnwrappedPrefix(const KvCacheManager& source, int rows, int width, bool ring) {
    if (!source.canExportUnwrappedPrefix(rows) || config_.key_layout != source.config_.key_layout ||
        config_.num_layers != source.config_.num_layers || config_.num_heads != source.config_.num_heads ||
        config_.head_dim != source.config_.head_dim || width <= 0 || width > config_.max_ar_len) {
      throw std::invalid_argument("Invalid session KV handoff");
    }
    const int from = source.cacheCapacity();
    const int to = config_.fixed_cache_capacity > 0 ? config_.fixed_cache_capacity : config_.context_len - width;
    const size_t elements = size_t(to) * config_.num_heads * config_.head_dim;
    if (rows > to) throw std::invalid_argument("Session prefix exceeds destination window");
    for (const auto& layer : layers_) {
      if (layer.key_in.size() < elements || layer.value_in.size() < elements)
        throw std::invalid_argument("Session destination slot is too small");
    }
    auto copy = [&](T* dst, const T* src, int lanes, int unit) {
      // Expansion on aliased storage must visit high addresses first.
      const bool backwards = dst == src && to > from;
      for (int index = 0; index < lanes; ++index) {
        const int lane = backwards ? lanes - 1 - index : index;
        std::memmove(dst + size_t(lane) * to * unit, src + size_t(lane) * from * unit,
                     size_t(rows) * unit * sizeof(T));
      }
      // Clear padding after every source row has been read.
      for (int lane = 0; lane < lanes; ++lane)
        std::fill_n(dst + (size_t(lane) * to + rows) * unit, size_t(to - rows) * unit, T{});
    };
    for (size_t layer = 0; layer < layers_.size(); ++layer) {
      const bool row_major = config_.key_layout == KeyLayout::RowMajor;
      copy(layers_[layer].key_in.data(), source.layers_[layer].key_in.data(),
           row_major ? config_.num_heads : config_.num_heads * config_.head_dim,
           row_major ? config_.head_dim : 1);
      copy(layers_[layer].value_in.data(), source.layers_[layer].value_in.data(),
           config_.num_heads, config_.head_dim);
    }
    cur_ar_len_ = width;
    ring_enabled_ = ring;
    window_.configure(to);
    window_.adoptLinearPrefix(rows, 0);
    return size_t(rows) * config_.num_layers * config_.num_heads * config_.head_dim * sizeof(T) * 2;
  }
  void switchDecodeWidth(int ar_len, int capacity) {
    if (capacity != cacheCapacity() || ar_len <= 0 || ar_len > config_.max_ar_len) {
      throw std::invalid_argument("Decode width switch must preserve KV capacity");
    }
    config_.fixed_cache_capacity = capacity;
    cur_ar_len_ = ar_len;
  }
  void enableRing(int valid_tokens, int64_t origin = 0);
  void update(int ar_len, int n_past, int n_update, const std::vector<bool>& selected = {});
  SingleAppendUndo checkpointSingleAppend(int64_t position) const;
  void rollbackSingleAppend(const SingleAppendUndo& checkpoint);

  void initAttentionMask(uint16_t* attention_mask,
                         const std::vector<int32_t>& attention_map,
                         int ar_len,
                         int n_past) const;
  void updateAttentionMask(uint16_t* attention_mask, int ar_len, int n_past, int n_update) const;

  const std::vector<KvLayerCache<T>>& layers() const { return layers_; }
  std::vector<KvLayerCache<T>>& layers() { return layers_; }
  size_t totalBytes() const;
  int visibleTokens(int64_t absolute_past) const;
  bool ringEnabled() const { return ring_enabled_; }
  const KvWindowState& window() const { return window_; }
  size_t shiftBytes() const { return shift_bytes_; }
  size_t deltaCommitBytes() const { return delta_commit_bytes_; }
  const char* layoutName() const { return ring_enabled_ ? "persistent-ring" : "persistent-linear"; }
  void resetProfile() { key_ms_ = value_ms_ = shift_ms_ = 0; overflow_updates_ = 0; }
  double keyMs() const { return key_ms_; }
  double valueMs() const { return value_ms_; }
  double shiftMs() const { return shift_ms_; }
  size_t overflowUpdates() const { return overflow_updates_; }

 private:
  struct KvCopySegment {
    KvCommitSegment geometry{};
    int source_start = 0;
    bool contiguous = true;
  };

  struct KvCopyPlan {
    std::array<KvCopySegment, 2> segments{};
    int segment_count = 0;
  };

  void rearrangeKey(KvLayerCache<T>& layer, int ar_len_dst);
  void rearrangeValue(KvLayerCache<T>& layer, int ar_len_dst);
  void updateKey(KvLayerCache<T>& layer, int n_past, int n_update, const std::vector<bool>& selected);
  void updateValue(KvLayerCache<T>& layer, int n_past, int n_update, const std::vector<bool>& selected);
  void shiftKey(KvLayerCache<T>& layer, int drop, int valid_tokens);
  void shiftValue(KvLayerCache<T>& layer, int drop, int valid_tokens);
  void updateKeyRing(KvLayerCache<T>& layer,
                     const KvCopyPlan& plan,
                     const std::vector<int>& source_rows);
  void updateValueRing(KvLayerCache<T>& layer,
                       const KvCopyPlan& plan,
                       const std::vector<int>& source_rows);
  KvCopyPlan buildCopyPlan(const KvCommitPlan& plan,
                           const std::vector<int>& source_rows) const;
  std::vector<int> selectSourceRows(int n_update, const std::vector<bool>& selected) const;
  int cacheCapacity() const;

  AotModelConfig config_;
  int cur_ar_len_ = 0;
  std::vector<KvLayerCache<T>> layers_;
  bool ring_enabled_ = false;
  KvWindowState window_;
  size_t shift_bytes_ = 0;
  size_t delta_commit_bytes_ = 0;
  double key_ms_ = 0, value_ms_ = 0, shift_ms_ = 0;
  size_t overflow_updates_ = 0;
};

extern template class KvCacheManager<uint8_t>;
extern template class KvCacheManager<uint16_t>;

}  // namespace dflash

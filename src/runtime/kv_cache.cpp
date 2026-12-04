#include "dflash/ablation_profile.hpp"
#include "dflash/kv_cache.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace dflash {

namespace {

template <typename T>
inline void copySmallOrBulk(T* destination, const T* source, int count) {
  switch (count) {
    case 0:
      return;
    case 1:
      destination[0] = source[0];
      return;
    case 2:
      destination[0] = source[0];
      destination[1] = source[1];
      return;
    case 3:
      destination[0] = source[0];
      destination[1] = source[1];
      destination[2] = source[2];
      return;
    case 4:
      destination[0] = source[0];
      destination[1] = source[1];
      destination[2] = source[2];
      destination[3] = source[3];
      return;
    default:
      std::memcpy(destination, source, static_cast<size_t>(count) * sizeof(T));
      return;
  }
}

}  // namespace

template <typename T>
KvCacheManager<T>::KvCacheManager(AotModelConfig config) : config_(config) {
  layers_.resize(config_.num_layers);
}

template <typename T>
void KvCacheManager<T>::init(int ar_len) {
  cur_ar_len_ = ar_len;
  ring_enabled_ = false;
  shift_bytes_ = 0;
  delta_commit_bytes_ = 0;
  const size_t cache_in_elems =
      static_cast<size_t>(config_.num_heads) * config_.head_dim * config_.max_cache_len;
  const size_t cache_out_elems =
      static_cast<size_t>(config_.num_heads) * config_.head_dim * config_.max_ar_len;
  for (auto& layer : layers_) {
    layer.key_in.assign(cache_in_elems, T{});
    layer.key_out.assign(cache_out_elems, T{});
    layer.value_in.assign(cache_in_elems, T{});
    layer.value_out.assign(cache_out_elems, T{});
  }
}

template <typename T>
size_t KvCacheManager<T>::initBoundInputs(int ar_len) {
  cur_ar_len_ = ar_len;
  ring_enabled_ = false;
  shift_bytes_ = 0;
  delta_commit_bytes_ = 0;
  const size_t required = static_cast<size_t>(config_.num_heads) * config_.head_dim * cacheCapacity();
  size_t bytes = 0;
  for (auto& layer : layers_) {
    if (layer.key_in.size() < required || layer.value_in.size() < required) {
      throw std::invalid_argument("Prefill KV input slots are smaller than the graph geometry");
    }
    // Preserve the initialized values of masked rows in the legacy prefill path.
    std::fill_n(layer.key_in.data(), layer.key_in.size(), T{});
    std::fill_n(layer.value_in.data(), layer.value_in.size(), T{});
    bytes += (layer.key_in.size() + layer.value_in.size()) * sizeof(T);
  }
  return bytes;
}

template <typename T>
size_t KvCacheManager<T>::totalBytes() const {
  size_t elems = 0;
  for (const auto& layer : layers_) {
    elems += layer.key_in.size() + layer.key_out.size() + layer.value_in.size() + layer.value_out.size();
  }
  return elems * sizeof(T);
}

template <typename T>
typename KvCacheManager<T>::SingleAppendUndo KvCacheManager<T>::checkpointSingleAppend(int64_t position) const {
  if (position < 0 || cur_ar_len_ != 1 || config_.key_layout != KeyLayout::DimensionMajor) {
    throw std::logic_error("Single append undo requires s1 dimension-major cache");
  }
  SingleAppendUndo checkpoint;
  checkpoint.window = window_;
  checkpoint.shift_bytes = shift_bytes_;
  checkpoint.delta_bytes = delta_commit_bytes_;
  checkpoint.full = !ring_enabled_ && position >= cacheCapacity();
  checkpoint.slot = ring_enabled_ ? window_.writeCursor() : static_cast<int>(position);
  const size_t width = static_cast<size_t>(config_.num_heads) * config_.head_dim;
  checkpoint.values.reserve(layers_.size() * width * 2 * (checkpoint.full ? config_.max_cache_len : 1));
  for (const auto& layer : layers_) {
    if (checkpoint.full) {
      checkpoint.values.insert(checkpoint.values.end(), layer.key_in.data(), layer.key_in.data() + layer.key_in.size());
      checkpoint.values.insert(checkpoint.values.end(), layer.value_in.data(), layer.value_in.data() + layer.value_in.size());
    } else {
      for (size_t row = 0; row < width; ++row) checkpoint.values.push_back(layer.key_in.data()[row * cacheCapacity() + checkpoint.slot]);
      for (int head = 0; head < config_.num_heads; ++head) {
        const T* source = layer.value_in.data() + (head * cacheCapacity() + checkpoint.slot) * config_.head_dim;
        checkpoint.values.insert(checkpoint.values.end(), source, source + config_.head_dim);
      }
    }
  }
  return checkpoint;
}

template <typename T>
void KvCacheManager<T>::rollbackSingleAppend(const SingleAppendUndo& checkpoint) {
  size_t offset = 0;
  const size_t width = static_cast<size_t>(config_.num_heads) * config_.head_dim;
  for (auto& layer : layers_) {
    if (checkpoint.full) {
      std::copy_n(checkpoint.values.data() + offset, layer.key_in.size(), layer.key_in.data());
      offset += layer.key_in.size();
      std::copy_n(checkpoint.values.data() + offset, layer.value_in.size(), layer.value_in.data());
      offset += layer.value_in.size();
    } else {
      for (size_t row = 0; row < width; ++row) layer.key_in.data()[row * cacheCapacity() + checkpoint.slot] = checkpoint.values.at(offset++);
      for (int head = 0; head < config_.num_heads; ++head) {
        T* destination = layer.value_in.data() + (head * cacheCapacity() + checkpoint.slot) * config_.head_dim;
        std::copy_n(checkpoint.values.data() + offset, config_.head_dim, destination);
        offset += config_.head_dim;
      }
    }
  }
  window_ = checkpoint.window;
  shift_bytes_ = checkpoint.shift_bytes;
  delta_commit_bytes_ = checkpoint.delta_bytes;
}

template <typename T>
void KvCacheManager<T>::initAttentionMask(uint16_t* attention_mask,
                                          const std::vector<int32_t>& attention_map,
                                          int ar_len,
                                          int n_past) const {
  if (static_cast<int>(attention_map.size()) > ar_len) {
    throw std::runtime_error("attention_map is larger than ar_len");
  }
  constexpr uint16_t neg_val = 0;
  constexpr uint16_t pos_val = 65535;
  std::fill_n(attention_mask, static_cast<size_t>(ar_len) * config_.context_len, neg_val);

  uint16_t* past_ptr = attention_mask;
  uint16_t* new_ptr = attention_mask + (config_.context_len - ar_len);
  for (int i = 0; i < ar_len; ++i) {
    if (attention_map[i] < 0) {
      std::fill_n(past_ptr, n_past, pos_val);
    } else {
      const int pidx = attention_map[i];
      const uint16_t* parent_ptr = attention_mask + static_cast<size_t>(pidx) * config_.context_len;
      std::memcpy(past_ptr, parent_ptr, static_cast<size_t>(config_.context_len) * sizeof(uint16_t));
    }
    new_ptr[i] = pos_val;
    past_ptr += config_.context_len;
    new_ptr += config_.context_len;
  }
}

template <typename T>
void KvCacheManager<T>::updateAttentionMask(uint16_t* attention_mask, int ar_len, int n_past, int n_update) const {
  constexpr uint16_t pos_val = 65535;
  uint16_t* cur_ptr = attention_mask + n_past;
  for (int i = 0; i < ar_len; ++i) {
    std::fill_n(cur_ptr, n_update, pos_val);
    cur_ptr += config_.context_len;
  }
}

template <typename T>
void KvCacheManager<T>::rearrange(int ar_len_dst) {
  if (cur_ar_len_ == ar_len_dst) return;
  if (ring_enabled_) throw std::logic_error("cannot rearrange an active ring KV cache");
  if (config_.fixed_cache_capacity > 0) {
    cur_ar_len_ = ar_len_dst;
    return;
  }
  for (auto& layer : layers_) {
    rearrangeKey(layer, ar_len_dst);
    rearrangeValue(layer, ar_len_dst);
  }
  cur_ar_len_ = ar_len_dst;
}

template <typename T>
int KvCacheManager<T>::cacheCapacity() const {
  if (config_.fixed_cache_capacity > 0) return config_.fixed_cache_capacity;
  return cur_ar_len_ == config_.context_len ? config_.context_len : config_.context_len - cur_ar_len_;
}

template <typename T>
void KvCacheManager<T>::enableRing(int valid_tokens, int64_t origin) {
  const int capacity = cacheCapacity();
  if (valid_tokens < 0 || valid_tokens > capacity) {
    throw std::invalid_argument("initial ring KV length is outside graph cache capacity");
  }
  window_.configure(capacity);
  window_.adoptLinearPrefix(valid_tokens, origin);
  ring_enabled_ = true;
}

template <typename T>
int KvCacheManager<T>::visibleTokens(int64_t absolute_past) const {
  if (ring_enabled_) return window_.validTokens();
  return static_cast<int>(std::min<int64_t>(std::max<int64_t>(0, absolute_past), cacheCapacity()));
}

template <typename T>
void KvCacheManager<T>::rearrangeKey(KvLayerCache<T>& layer, int ar_len_dst) {
  const int src_cache_num = (cur_ar_len_ == config_.context_len) ? config_.context_len : config_.context_len - cur_ar_len_;
  const int dst_cache_num = config_.context_len - ar_len_dst;
  T* read_ptr = layer.key_in.data();
  T* write_ptr = layer.key_in.data();
  if (config_.key_layout == KeyLayout::RowMajor) {
    if (src_cache_num > dst_cache_num) {
      for (int head = 0; head < config_.num_heads; ++head) {
        std::memmove(write_ptr, read_ptr, static_cast<size_t>(dst_cache_num) * config_.head_dim * sizeof(T));
        read_ptr += src_cache_num * config_.head_dim;
        write_ptr += dst_cache_num * config_.head_dim;
      }
    } else {
      read_ptr += static_cast<size_t>(config_.head_dim) * (config_.num_heads - 1) * src_cache_num;
      write_ptr += static_cast<size_t>(config_.head_dim) * (config_.num_heads - 1) * dst_cache_num;
      for (int head = 0; head < config_.num_heads; ++head) {
        std::memmove(write_ptr, read_ptr, static_cast<size_t>(src_cache_num) * config_.head_dim * sizeof(T));
        read_ptr -= src_cache_num * config_.head_dim;
        write_ptr -= dst_cache_num * config_.head_dim;
      }
    }
    return;
  }
  const int n_iter = config_.head_dim * config_.num_heads;

  if (src_cache_num > dst_cache_num) {
    for (int i = 0; i < n_iter; ++i) {
      std::memmove(write_ptr, read_ptr, static_cast<size_t>(dst_cache_num) * sizeof(T));
      read_ptr += src_cache_num;
      write_ptr += dst_cache_num;
    }
  } else {
    read_ptr += static_cast<size_t>(n_iter - 1) * src_cache_num;
    write_ptr += static_cast<size_t>(n_iter - 1) * dst_cache_num;
    for (int i = 0; i < n_iter; ++i) {
      std::memmove(write_ptr, read_ptr, static_cast<size_t>(src_cache_num) * sizeof(T));
      read_ptr -= src_cache_num;
      write_ptr -= dst_cache_num;
    }
  }
}

template <typename T>
void KvCacheManager<T>::rearrangeValue(KvLayerCache<T>& layer, int ar_len_dst) {
  const int src_cache_num = (cur_ar_len_ == config_.context_len) ? config_.context_len : config_.context_len - cur_ar_len_;
  const int dst_cache_num = config_.context_len - ar_len_dst;
  T* read_ptr = layer.value_in.data();
  T* write_ptr = layer.value_in.data();

  if (src_cache_num > dst_cache_num) {
    for (int i = 0; i < config_.num_heads; ++i) {
      std::memmove(write_ptr, read_ptr, static_cast<size_t>(dst_cache_num) * config_.head_dim * sizeof(T));
      read_ptr += src_cache_num * config_.head_dim;
      write_ptr += dst_cache_num * config_.head_dim;
    }
  } else {
    read_ptr += static_cast<size_t>(config_.head_dim) * (config_.num_heads - 1) * src_cache_num;
    write_ptr += static_cast<size_t>(config_.head_dim) * (config_.num_heads - 1) * dst_cache_num;
    for (int i = 0; i < config_.num_heads; ++i) {
      std::memmove(write_ptr, read_ptr, static_cast<size_t>(src_cache_num) * config_.head_dim * sizeof(T));
      read_ptr -= src_cache_num * config_.head_dim;
      write_ptr -= dst_cache_num * config_.head_dim;
    }
  }
}

template <typename T>
void KvCacheManager<T>::update(int ar_len, int n_past, int n_update, const std::vector<bool>& selected) {
  ablation::Scope ablation_scope(ablation::KV);
  const size_t bytes_before = shift_bytes_ + delta_commit_bytes_;
  if (cur_ar_len_ != ar_len) {
    throw std::runtime_error("KV cache ar_len mismatch; call rearrange first");
  }
  if (n_update < 0 || n_update > ar_len) {
    throw std::invalid_argument("KV update count is outside graph AR length");
  }
#if XBLAST_FINE_GRAINED_KV_PROFILE
  using Timer = std::chrono::steady_clock;
  auto duration = [](Timer::time_point start) {
    return std::chrono::duration<double, std::milli>(Timer::now() - start).count();
  };
#endif
  if (ring_enabled_) {
    const auto source_rows = selected.empty() ? std::vector<int>{} : selectSourceRows(n_update, selected);
    const auto plan = window_.planAppend(n_update);
    const auto copy_plan = buildCopyPlan(plan, source_rows);
    for (auto& layer : layers_) {
#if XBLAST_FINE_GRAINED_KV_PROFILE
      auto start = Timer::now();
#endif
      updateKeyRing(layer, copy_plan, source_rows);
#if XBLAST_FINE_GRAINED_KV_PROFILE
      key_ms_ += duration(start);
      start = Timer::now();
#endif
      updateValueRing(layer, copy_plan, source_rows);
#if XBLAST_FINE_GRAINED_KV_PROFILE
      value_ms_ += duration(start);
#endif
    }
    window_.apply(plan);
  } else {
    const int capacity = cacheCapacity();
    const int valid_tokens = std::min(std::max(n_past, 0), capacity);
    const int drop = std::max(0, valid_tokens + n_update - capacity);
    if (drop > 0) {
#if XBLAST_FINE_GRAINED_KV_PROFILE
      const auto shift_start = Timer::now();
#endif
      ++overflow_updates_;
      const int remain = valid_tokens - drop;
      for (auto& layer : layers_) {
        shiftKey(layer, drop, valid_tokens);
        shiftValue(layer, drop, valid_tokens);
      }
      shift_bytes_ += static_cast<size_t>(remain) * config_.num_heads * config_.head_dim *
                      layers_.size() * 2 * sizeof(T);
#if XBLAST_FINE_GRAINED_KV_PROFILE
      shift_ms_ += duration(shift_start);
#endif
    }
    const int write_position = valid_tokens - drop;
    for (auto& layer : layers_) {
#if XBLAST_FINE_GRAINED_KV_PROFILE
      auto start = Timer::now();
#endif
      updateKey(layer, write_position, n_update, selected);
#if XBLAST_FINE_GRAINED_KV_PROFILE
      key_ms_ += duration(start);
      start = Timer::now();
#endif
      updateValue(layer, write_position, n_update, selected);
#if XBLAST_FINE_GRAINED_KV_PROFILE
      value_ms_ += duration(start);
#endif
    }
  }
  delta_commit_bytes_ += static_cast<size_t>(n_update) * config_.num_heads * config_.head_dim *
                         layers_.size() * 2 * sizeof(T);
  ablation::copied(ablation::KV,shift_bytes_ + delta_commit_bytes_ - bytes_before);
}

template <typename T>
typename KvCacheManager<T>::KvCopyPlan KvCacheManager<T>::buildCopyPlan(
    const KvCommitPlan& plan,
    const std::vector<int>& source_rows) const {
  KvCopyPlan copy_plan;
  copy_plan.segment_count = plan.segment_count;
  for (int segment_idx = 0; segment_idx < plan.segment_count; ++segment_idx) {
    const auto& segment = plan.segments[static_cast<size_t>(segment_idx)];
    auto& copy_segment = copy_plan.segments[static_cast<size_t>(segment_idx)];
    copy_segment.geometry = segment;
    copy_segment.source_start = source_rows.empty()
                                    ? segment.src_row
                                    : source_rows[static_cast<size_t>(segment.src_row)];
    copy_segment.contiguous = source_rows.empty() || segment.count <= 1;
    if (!copy_segment.contiguous) {
      copy_segment.contiguous = true;
      for (int i = 1; i < segment.count; ++i) {
        if (source_rows[static_cast<size_t>(segment.src_row + i)] != copy_segment.source_start + i) {
          copy_segment.contiguous = false;
          break;
        }
      }
    }
  }
  return copy_plan;
}

template <typename T>
std::vector<int> KvCacheManager<T>::selectSourceRows(int n_update,
                                                      const std::vector<bool>& selected) const {
  std::vector<int> rows;
  rows.reserve(static_cast<size_t>(n_update));
  if (selected.empty()) {
    for (int i = 0; i < n_update; ++i) rows.push_back(i);
    return rows;
  }
  for (int i = 0; i < static_cast<int>(selected.size()) && static_cast<int>(rows.size()) < n_update; ++i) {
    if (selected[static_cast<size_t>(i)]) rows.push_back(i);
  }
  if (static_cast<int>(rows.size()) != n_update) {
    throw std::invalid_argument("selected KV rows contain fewer entries than n_update");
  }
  return rows;
}

template <typename T>
void KvCacheManager<T>::shiftKey(KvLayerCache<T>& layer, int drop, int valid_tokens) {
  const int remain = valid_tokens - drop;
  if (config_.key_layout == KeyLayout::RowMajor) {
    const int stride = cacheCapacity() * config_.head_dim;
    T* base = layer.key_in.data();
    for (int head = 0; head < config_.num_heads; ++head) {
      T* rows = base + static_cast<size_t>(head) * stride;
      std::memmove(rows,
                   rows + static_cast<size_t>(drop) * config_.head_dim,
                   static_cast<size_t>(remain) * config_.head_dim * sizeof(T));
    }
    return;
  }
  const int stride = cacheCapacity();
  T* base = layer.key_in.data();
  const int lanes = config_.head_dim * config_.num_heads;
  for (int lane = 0; lane < lanes; ++lane) {
    T* row = base + static_cast<size_t>(lane) * stride;
    std::memmove(row, row + drop, static_cast<size_t>(remain) * sizeof(T));
  }
}

template <typename T>
void KvCacheManager<T>::shiftValue(KvLayerCache<T>& layer, int drop, int valid_tokens) {
  const int remain = valid_tokens - drop;
  const int stride = cacheCapacity() * config_.head_dim;
  T* base = layer.value_in.data();
  for (int head = 0; head < config_.num_heads; ++head) {
    T* rows = base + static_cast<size_t>(head) * stride;
    std::memmove(rows,
                 rows + static_cast<size_t>(drop) * config_.head_dim,
                 static_cast<size_t>(remain) * config_.head_dim * sizeof(T));
  }
}

template <typename T>
void KvCacheManager<T>::updateKeyRing(KvLayerCache<T>& layer,
                                      const KvCopyPlan& plan,
                                      const std::vector<int>& source_rows) {
  if (config_.key_layout == KeyLayout::RowMajor) {
    const int input_stride = cacheCapacity() * config_.head_dim;
    const int output_stride = cur_ar_len_ * config_.head_dim;
    T* input = layer.key_in.data();
    const T* output = layer.key_out.data();
    for (int head = 0; head < config_.num_heads; ++head) {
      T* input_rows = input + static_cast<size_t>(head) * input_stride;
      const T* output_rows = output + static_cast<size_t>(head) * output_stride;
      for (int segment_idx = 0; segment_idx < plan.segment_count; ++segment_idx) {
        const auto& copy_segment = plan.segments[static_cast<size_t>(segment_idx)];
        const auto& segment = copy_segment.geometry;
        if (copy_segment.contiguous) {
          copySmallOrBulk(input_rows + static_cast<size_t>(segment.dst_row) * config_.head_dim,
                          output_rows + static_cast<size_t>(copy_segment.source_start) * config_.head_dim,
                          segment.count * config_.head_dim);
        } else {
          for (int i = 0; i < segment.count; ++i) {
            const int compact_row = segment.src_row + i;
            const int source_row = source_rows[static_cast<size_t>(compact_row)];
            std::memcpy(input_rows + static_cast<size_t>(segment.dst_row + i) * config_.head_dim,
                        output_rows + static_cast<size_t>(source_row) * config_.head_dim,
                        static_cast<size_t>(config_.head_dim) * sizeof(T));
          }
        }
      }
    }
    return;
  }
  const int input_stride = cacheCapacity();
  const int output_stride = cur_ar_len_;
  T* input = layer.key_in.data();
  const T* output = layer.key_out.data();
  const int lanes = config_.head_dim * config_.num_heads;
  for (int lane = 0; lane < lanes; ++lane) {
    T* input_row = input + static_cast<size_t>(lane) * input_stride;
    const T* output_row = output + static_cast<size_t>(lane) * output_stride;
    for (int segment_idx = 0; segment_idx < plan.segment_count; ++segment_idx) {
      const auto& copy_segment = plan.segments[static_cast<size_t>(segment_idx)];
      const auto& segment = copy_segment.geometry;
      if (copy_segment.contiguous) {
        copySmallOrBulk(input_row + segment.dst_row,
                        output_row + copy_segment.source_start,
                        segment.count);
      } else {
        for (int i = 0; i < segment.count; ++i) {
          const int compact_row = segment.src_row + i;
          input_row[segment.dst_row + i] = output_row[source_rows[static_cast<size_t>(compact_row)]];
        }
      }
    }
  }
}

template <typename T>
void KvCacheManager<T>::updateValueRing(KvLayerCache<T>& layer,
                                        const KvCopyPlan& plan,
                                        const std::vector<int>& source_rows) {
  const int input_stride = cacheCapacity() * config_.head_dim;
  const int output_stride = cur_ar_len_ * config_.head_dim;
  T* input = layer.value_in.data();
  const T* output = layer.value_out.data();
  for (int head = 0; head < config_.num_heads; ++head) {
    T* input_rows = input + static_cast<size_t>(head) * input_stride;
    const T* output_rows = output + static_cast<size_t>(head) * output_stride;
    for (int segment_idx = 0; segment_idx < plan.segment_count; ++segment_idx) {
      const auto& copy_segment = plan.segments[static_cast<size_t>(segment_idx)];
      const auto& segment = copy_segment.geometry;
      if (copy_segment.contiguous) {
        copySmallOrBulk(input_rows + static_cast<size_t>(segment.dst_row) * config_.head_dim,
                        output_rows + static_cast<size_t>(copy_segment.source_start) * config_.head_dim,
                        segment.count * config_.head_dim);
      } else {
        for (int i = 0; i < segment.count; ++i) {
          const int compact_row = segment.src_row + i;
          const int source_row = source_rows[static_cast<size_t>(compact_row)];
          std::memcpy(input_rows + static_cast<size_t>(segment.dst_row + i) * config_.head_dim,
                      output_rows + static_cast<size_t>(source_row) * config_.head_dim,
                      static_cast<size_t>(config_.head_dim) * sizeof(T));
        }
      }
    }
  }
}

template <typename T>
void KvCacheManager<T>::updateKey(KvLayerCache<T>& layer, int n_past, int n_update, const std::vector<bool>& selected) {
  if (config_.key_layout == KeyLayout::RowMajor) {
    T* write_ptr = layer.key_in.data() + static_cast<size_t>(n_past) * config_.head_dim;
    T* read_ptr = layer.key_out.data();
    const int iter_size = cacheCapacity() * config_.head_dim;
    const int out_size = cur_ar_len_ * config_.head_dim;
    if (selected.empty()) {
      const size_t copy_bytes = static_cast<size_t>(n_update) * config_.head_dim * sizeof(T);
      for (int head = 0; head < config_.num_heads; ++head) {
        std::memcpy(write_ptr, read_ptr, copy_bytes);
        write_ptr += iter_size;
        read_ptr += out_size;
      }
      return;
    }
    for (int head = 0; head < config_.num_heads; ++head) {
      T* output_row = write_ptr;
      const T* input_row = read_ptr;
      int copied = 0;
      for (bool is_selected : selected) {
        if (is_selected) {
          std::memcpy(output_row, input_row, static_cast<size_t>(config_.head_dim) * sizeof(T));
          output_row += config_.head_dim;
          ++copied;
        }
        input_row += config_.head_dim;
        if (copied == n_update) break;
      }
      write_ptr += iter_size;
      read_ptr += out_size;
    }
    return;
  }
  T* write_ptr = layer.key_in.data() + n_past;
  T* read_ptr = layer.key_out.data();
  const int iter_size = cacheCapacity();
  const int out_size = cur_ar_len_;
  const int n_iter = config_.head_dim * config_.num_heads;

  if (selected.empty()) {
    const size_t copy_bytes = static_cast<size_t>(n_update) * sizeof(T);
    for (int i = 0; i < n_iter; ++i) {
      std::memcpy(write_ptr, read_ptr, copy_bytes);
      write_ptr += iter_size;
      read_ptr += out_size;
    }
    return;
  }

  std::vector<int> true_indices;
  true_indices.reserve(n_update);
  for (int i = 0; i < static_cast<int>(selected.size()) && static_cast<int>(true_indices.size()) < n_update; ++i) {
    if (selected[i]) true_indices.push_back(i);
  }
  for (int i = 0; i < n_iter; ++i) {
    for (int j = 0; j < n_update; ++j) write_ptr[j] = read_ptr[true_indices[j]];
    write_ptr += iter_size;
    read_ptr += out_size;
  }
}

template <typename T>
void KvCacheManager<T>::updateValue(KvLayerCache<T>& layer, int n_past, int n_update, const std::vector<bool>& selected) {
  T* write_ptr = layer.value_in.data() + static_cast<size_t>(n_past) * config_.head_dim;
  T* read_ptr = layer.value_out.data();
  const int iter_size = cacheCapacity() * config_.head_dim;
  const int out_size = cur_ar_len_ * config_.head_dim;

  if (selected.empty()) {
    const size_t copy_bytes = static_cast<size_t>(n_update) * config_.head_dim * sizeof(T);
    for (int i = 0; i < config_.num_heads; ++i) {
      std::memcpy(write_ptr, read_ptr, copy_bytes);
      write_ptr += iter_size;
      read_ptr += out_size;
    }
    return;
  }

  for (int i = 0; i < config_.num_heads; ++i) {
    T* wp = write_ptr;
    T* rp = read_ptr;
    int copied = 0;
    for (bool sel : selected) {
      if (sel) {
        std::memcpy(wp, rp, static_cast<size_t>(config_.head_dim) * sizeof(T));
        wp += config_.head_dim;
        ++copied;
      }
      rp += config_.head_dim;
      if (copied == n_update) break;
    }
    write_ptr += iter_size;
    read_ptr += out_size;
  }
}

template class KvCacheManager<uint8_t>;
template class KvCacheManager<uint16_t>;

}  // namespace dflash

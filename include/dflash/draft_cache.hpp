#include "dflash/ablation_profile.hpp"
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "dflash/kv_window.hpp"
#include "dflash/runtime_session.hpp"

namespace dflash {

struct DraftCacheState {
  struct Snapshot {
    std::vector<std::vector<uint16_t>> keys, values;
    dflash::KvWindowState window;
    int64_t origin = 0;
    int tokens = 0;
    size_t bytes = 0;
    bool compact = false;
  };

  Snapshot snapshot(bool compact = false) const {
    if (compact && (origin != 0 || tokens <= 0 || tokens > context)) {
      throw std::invalid_argument("Compact Draft snapshot requires an unwrapped prefix");
    }
    Snapshot result;
    result.window = window;
    result.origin = origin;
    result.tokens = tokens;
    result.compact = compact;
    const size_t elements = size_t(compact ? tokens : context) * head_dim;
    for (int index = 0; index < layers * heads; ++index) {
      const auto* key_data = persistent ? persistent_key.at(index) : key.at(index).data();
      const auto* value_data = persistent ? persistent_value.at(index) : value.at(index).data();
      result.keys.emplace_back(key_data, key_data + elements);
      result.values.emplace_back(value_data, value_data + elements);
      result.bytes += elements * sizeof(uint16_t) * 2;
    }
    return result;
  }

  void restore(const Snapshot& saved, int prefix_rows = -1) {
    if (prefix_rows >= 0 && (!saved.compact || prefix_rows > saved.tokens)) {
      throw std::invalid_argument("Draft snapshot does not cover the requested prefix");
    }
    const int restored_rows = prefix_rows < 0 ? saved.tokens : prefix_rows;
    const size_t saved_elements = size_t(saved.compact ? saved.tokens : context) * head_dim;
    const size_t copy_elements = saved.compact ? size_t(restored_rows) * head_dim : saved_elements;
    if (!persistent) ensureFallbackStorage();
    if (saved.keys.size() != size_t(layers * heads) || saved.values.size() != saved.keys.size()) {
      throw std::runtime_error("Draft snapshot layer mismatch");
    }
    for (int index = 0; index < layers * heads; ++index) {
      if (saved.keys[index].size() != saved_elements || saved.values[index].size() != saved_elements) {
        throw std::runtime_error("Draft snapshot shape mismatch");
      }
      auto* key_data = persistent ? persistent_key.at(index) : key.at(index).data();
      auto* value_data = persistent ? persistent_value.at(index) : value.at(index).data();
      std::copy_n(saved.keys[index].data(), copy_elements, key_data);
      std::copy_n(saved.values[index].data(), copy_elements, value_data);
    }
    window = saved.window;
    origin = saved.origin;
    tokens = restored_rows;
    if (saved.compact && ring) window.adoptLinearPrefix(tokens, origin);
  }

  int layers = 0;
  int heads = 0;
  int head_dim = 0;
  int context = 0;
  int64_t origin = 0;
  int tokens = 0;
  bool allow_persistent = true;
  bool persistent = false;
  bool ring = false;
  dflash::KvWindowState window;
  std::vector<std::vector<uint16_t>> key;
  std::vector<std::vector<uint16_t>> value;
  std::vector<uint16_t*> persistent_key;
  std::vector<uint16_t*> persistent_value;
  size_t full_input_copy_bytes = 0;
  size_t delta_commit_bytes = 0;
  size_t shift_bytes = 0;
  size_t mask_fill_bytes = 0;

  void init(int layer_count, int head_count, int dim, int context_rows) {
    layers = layer_count;
    heads = head_count;
    head_dim = dim;
    context = context_rows;
    origin = 0;
    tokens = 0;
    persistent = false;
    window.configure(context);
    persistent_key.clear();
    persistent_value.clear();
    full_input_copy_bytes = 0;
    delta_commit_bytes = 0;
    shift_bytes = 0;
    mask_fill_bytes = 0;
    const char* persistent_env = std::getenv("DFLASH_DRAFT_KV_PERSISTENT");
    allow_persistent = !(persistent_env && std::string(persistent_env) == "0");
    const char* layout_env = std::getenv("DFLASH_DRAFT_KV_LAYOUT");
    const std::string layout = layout_env ? layout_env : "linear";
    if (layout != "linear" && layout != "ring") {
      throw std::invalid_argument("DFLASH_DRAFT_KV_LAYOUT must be linear or ring");
    }
    ring = layout == "ring";
    if (ring && !allow_persistent) {
      throw std::invalid_argument("Draft ring layout requires persistent Draft KV slots");
    }
    if (!allow_persistent) ensureFallbackStorage();
  }

  void ensureFallbackStorage() {
    if (!key.empty() && !value.empty()) return;
    key.assign(static_cast<size_t>(layers * heads),
               std::vector<uint16_t>(static_cast<size_t>(context) * head_dim, 0));
    value = key;
  }

  bool bindPersistentInputs(dflash::DraftGraphSession& draft) {
    if (!allow_persistent || !draft.binding().cache_aware) return false;
    std::vector<uint16_t*> next_key(static_cast<size_t>(layers * heads), nullptr);
    std::vector<uint16_t*> next_value(static_cast<size_t>(layers * heads), nullptr);
    const size_t required_bytes = static_cast<size_t>(context) * head_dim * sizeof(uint16_t);
    auto& inputs = draft.inputs();
    for (int layer = 0; layer < layers; ++layer) {
      for (int h = 0; h < heads; ++h) {
        const int s = slot(layer, h);
        const int key_idx = pastKeyInputIndex(layer, h);
        const int value_idx = pastValueInputIndex(layer, h);
        if (key_idx < 0 || value_idx < 0 ||
            key_idx >= static_cast<int>(inputs.size()) ||
            value_idx >= static_cast<int>(inputs.size()) ||
            inputs[static_cast<size_t>(key_idx)].host.size() < required_bytes ||
            inputs[static_cast<size_t>(value_idx)].host.size() < required_bytes) {
          return false;
        }
        next_key[static_cast<size_t>(s)] =
            reinterpret_cast<uint16_t*>(inputs[static_cast<size_t>(key_idx)].host.data());
        next_value[static_cast<size_t>(s)] =
            reinterpret_cast<uint16_t*>(inputs[static_cast<size_t>(value_idx)].host.data());
      }
    }
    persistent_key = std::move(next_key);
    persistent_value = std::move(next_value);
    persistent = true;
    const char* state_c = std::getenv("XBLAST_STATE_C");
    const bool logical_reset = state_c && std::string(state_c) == "1";
    for (int layer = 0; layer < layers; ++layer) {
      for (int h = 0; h < heads; ++h) {
        const int s = slot(layer, h);
        const int key_idx = pastKeyInputIndex(layer, h);
        const int value_idx = pastValueInputIndex(layer, h);
        if (!logical_reset) {
          std::fill(inputs[static_cast<size_t>(key_idx)].host.begin(),
                    inputs[static_cast<size_t>(key_idx)].host.end(), 0);
          std::fill(inputs[static_cast<size_t>(value_idx)].host.begin(),
                    inputs[static_cast<size_t>(value_idx)].host.end(), 0);
        }
        persistent_key[static_cast<size_t>(s)] =
            reinterpret_cast<uint16_t*>(inputs[static_cast<size_t>(key_idx)].host.data());
        persistent_value[static_cast<size_t>(s)] =
            reinterpret_cast<uint16_t*>(inputs[static_cast<size_t>(value_idx)].host.data());
      }
    }
    key.clear();
    value.clear();
    key.shrink_to_fit();
    value.shrink_to_fit();
    return true;
  }

  int slot(int layer, int head) const { return layer * heads + head; }
  int pastKeyInputIndex(int layer, int head) const { return 8 + layer * heads * 2 + head; }
  int pastValueInputIndex(int layer, int head) const { return 8 + layer * heads * 2 + heads + head; }
  int presentKeyOutputIndex(int layer, int head) const { return 1 + layer * heads * 2 + head; }
  int presentValueOutputIndex(int layer, int head) const { return 1 + layer * heads * 2 + heads + head; }

  void reset(int64_t new_origin = 0) {
    origin = new_origin;
    tokens = 0;
    window.reset(new_origin);
    if (persistent) return;
    ensureFallbackStorage();
    for (auto& cache : key) std::fill(cache.begin(), cache.end(), 0);
    for (auto& cache : value) std::fill(cache.begin(), cache.end(), 0);
  }

  void fillInputs(dflash::DraftGraphSession& draft) const {
  ablation::Scope ablation_scope(ablation::Staging);
    if (persistent) return;
    const_cast<DraftCacheState*>(this)->ensureFallbackStorage();
    auto& inputs = draft.inputs();
    for (int layer = 0; layer < layers; ++layer) {
      for (int h = 0; h < heads; ++h) {
        const int s = slot(layer, h);
        const int key_idx = pastKeyInputIndex(layer, h);
        const int value_idx = pastValueInputIndex(layer, h);
        if (key_idx >= 0 && key_idx < static_cast<int>(inputs.size())) {
          auto& dst = inputs[static_cast<size_t>(key_idx)];
          const size_t bytes = std::min(dst.host.size(), key[static_cast<size_t>(s)].size() * sizeof(uint16_t));
          std::memcpy(dst.host.data(), key[static_cast<size_t>(s)].data(), bytes);
          ablation::copied(ablation::Staging,bytes);
          const_cast<DraftCacheState*>(this)->full_input_copy_bytes += bytes;
          if (bytes < dst.host.size()) std::fill(dst.host.begin() + static_cast<std::ptrdiff_t>(bytes), dst.host.end(), 0);
        }
        if (value_idx >= 0 && value_idx < static_cast<int>(inputs.size())) {
          auto& dst = inputs[static_cast<size_t>(value_idx)];
          const size_t bytes = std::min(dst.host.size(), value[static_cast<size_t>(s)].size() * sizeof(uint16_t));
          std::memcpy(dst.host.data(), value[static_cast<size_t>(s)].data(), bytes);
          ablation::copied(ablation::Staging,bytes);
          const_cast<DraftCacheState*>(this)->full_input_copy_bytes += bytes;
          if (bytes < dst.host.size()) std::fill(dst.host.begin() + static_cast<std::ptrdiff_t>(bytes), dst.host.end(), 0);
        }
      }
    }
  }

  void dropOldRows(int drop) {
  ablation::Scope ablation_scope(ablation::KV);
    if (ring) throw std::logic_error("Draft ring layout must not shift old KV rows");
    if (drop <= 0) return;
    drop = std::min(drop, tokens);
    const int remain = tokens - drop;
    auto moveRows = [&](uint16_t* cache) {
      const size_t move_bytes = static_cast<size_t>(remain) * head_dim * sizeof(uint16_t);
      std::memmove(cache,
                   cache + static_cast<int64_t>(drop) * head_dim,
                   move_bytes);
      if (!persistent) {
        std::fill(cache + static_cast<int64_t>(remain) * head_dim,
                  cache + static_cast<int64_t>(context) * head_dim, 0);
      }
      shift_bytes += move_bytes;
      ablation::copied(ablation::KV,move_bytes);
    };
    for (int s = 0; s < layers * heads; ++s) {
      if (persistent) {
        moveRows(persistent_key[static_cast<size_t>(s)]);
        moveRows(persistent_value[static_cast<size_t>(s)]);
      } else {
        moveRows(key[static_cast<size_t>(s)].data());
        moveRows(value[static_cast<size_t>(s)].data());
      }
    }
    origin += drop;
    tokens = remain;
  }

  void appendOutputs(const dflash::DraftGraphSession& draft, int count) {
  ablation::Scope ablation_scope(ablation::KV);
    count = std::max(0, std::min(count, context));
    if (count <= 0) return;
    if (!ring && tokens + count > context) dropOldRows(tokens + count - context);
    const auto& outputs = draft.outputs();
    const int dst_row = tokens;
    const auto ring_plan = ring ? window.planAppend(count) : dflash::KvCommitPlan{};
    auto copyRows = [&](const dflash::TensorBuffer& src, uint16_t* dst) {
      const auto* src_ptr = reinterpret_cast<const uint16_t*>(src.host.data());
      const size_t src_elems = src.host.size() / sizeof(uint16_t);
      if (!ring) {
        const size_t elems = std::min<size_t>(static_cast<size_t>(count) * head_dim, src_elems);
        std::copy(src_ptr, src_ptr + elems, dst + static_cast<int64_t>(dst_row) * head_dim);
        delta_commit_bytes += elems * sizeof(uint16_t);
        ablation::copied(ablation::KV,elems*sizeof(uint16_t));
        return;
      }
      if (static_cast<size_t>(count) * head_dim > src_elems) {
        throw std::runtime_error("Draft present-KV output is smaller than ring commit plan");
      }
      ablation::copied(ablation::KV,count*head_dim*sizeof(uint16_t));
      delta_commit_bytes += dflash::copyKvRows(dst, src_ptr, head_dim * sizeof(uint16_t), ring_plan);
    };
    for (int layer = 0; layer < layers; ++layer) {
      for (int h = 0; h < heads; ++h) {
        const int s = slot(layer, h);
        const int key_idx = presentKeyOutputIndex(layer, h);
        const int value_idx = presentValueOutputIndex(layer, h);
        if (key_idx >= 0 && key_idx < static_cast<int>(outputs.size())) {
          const auto& src = outputs[static_cast<size_t>(key_idx)];
          uint16_t* dst = persistent ? persistent_key[static_cast<size_t>(s)] : key[static_cast<size_t>(s)].data();
          copyRows(src, dst);
        } else if (ring) {
          throw std::runtime_error("Draft present-key output is missing for ring commit");
        }
        if (value_idx >= 0 && value_idx < static_cast<int>(outputs.size())) {
          const auto& src = outputs[static_cast<size_t>(value_idx)];
          uint16_t* dst = persistent ? persistent_value[static_cast<size_t>(s)] : value[static_cast<size_t>(s)].data();
          copyRows(src, dst);
        } else if (ring) {
          throw std::runtime_error("Draft present-value output is missing for ring commit");
        }
      }
    }
    if (ring) {
      window.apply(ring_plan);
      origin = window.origin();
      tokens = window.validTokens();
    } else {
      tokens += count;
    }
  }

  bool physicalSlotValid(int slot_index) const {
    return ring ? window.physicalSlotValid(slot_index) : slot_index >= 0 && slot_index < tokens;
  }

  const char* layoutName() const {
    if (!persistent) return "cpu-vector";
    return ring ? "persistent-ring" : "persistent-linear";
  }
};

}

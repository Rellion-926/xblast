#include "dflash/ablation_profile.hpp"
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "dflash/draft_cache.hpp"
#include "dflash/runtime_clock.hpp"
#include "dflash/state_workspace.hpp"

namespace dflash {

inline void fillDraftCacheMaskScale(dflash::DraftGraphSession& draft,
                             DraftCacheState& cache,
                             int delta_count,
                             bool include_noise,
                             const dflash::DraftTensorGeometry& geom) {
  const auto& binding = draft.binding();
  if (binding.mask_scale_inputs.empty()) return;
  const int total_len = geom.cache_context + geom.cache_ar_len;
  std::vector<float> mask(static_cast<size_t>(geom.block) * static_cast<size_t>(total_len), -20.0f);
  delta_count = std::max(0, std::min(delta_count, geom.cache_delta));
  for (int row = 0; row < geom.block; ++row) {
    float* dst = mask.data() + static_cast<size_t>(row) * static_cast<size_t>(total_len);
    for (int i = 0; i < geom.cache_context; ++i) {
      if (cache.physicalSlotValid(i)) dst[i] = 0.0f;
    }
    for (int i = 0; i < delta_count; ++i) dst[geom.cache_context + i] = 0.0f;
    if (include_noise) {
      for (int i = 0; i < geom.block; ++i) dst[geom.cache_context + geom.cache_delta + i] = 0.0f;
    }
  }
  std::vector<float> scale(mask.size(), 1.0f / std::sqrt(static_cast<float>(geom.head_dim)));
  dflash::fillFloatBuffer(draft.inputs()[binding.mask_scale_inputs[0]], mask);
  cache.mask_fill_bytes += mask.size() * sizeof(float);
  if (binding.mask_scale_inputs.size() > 1) {
    dflash::fillFloatBuffer(draft.inputs()[binding.mask_scale_inputs[1]], scale);
    cache.mask_fill_bytes += scale.size() * sizeof(float);
  }
}

inline void prepareDraftMetadata(dflash::DraftGraphSession& draft, DraftCacheState& cache,
                          int64_t start, int count, bool include_noise,
                          const dflash::DraftTensorGeometry& geometry, dflash::StateWorkspace& workspace) {
  ablation::Scope ablation_scope(ablation::Auxiliary);
  const auto rope_start = Clock::now();
  if (workspace.optimize_inputs) workspace.fillRope(draft, start, count, geometry);
  else dflash::fillDraftRopeInputs(draft.inputs(), draft.binding(), start, count, geometry);
  workspace.profile.rope_ms += elapsedMs(rope_start, Clock::now());
  const auto mask_start = Clock::now();
  if (!workspace.optimize_inputs) {
    fillDraftCacheMaskScale(draft, cache, count, include_noise, geometry);
    ++workspace.profile.mask_writes;
    ++workspace.profile.scale_writes;
  } else {
    const auto& indices = draft.binding().mask_scale_inputs;
    if (!indices.empty()) {
      const int columns = geometry.cache_context + geometry.cache_ar_len;
      workspace.mask.assign(size_t(geometry.block) * columns, -20.0f);
      for (int row = 0; row < geometry.block; ++row) {
        float* output = workspace.mask.data() + row * columns;
        for (int slot = 0; slot < geometry.cache_context; ++slot) if (cache.physicalSlotValid(slot)) output[slot] = 0.0f;
        std::fill_n(output + geometry.cache_context, count, 0.0f);
        if (include_noise) std::fill_n(output + geometry.cache_context + geometry.cache_delta, geometry.block, 0.0f);
      }
      if (!workspace.mask_ready || workspace.mask != workspace.last_mask) {
        dflash::fillFloatBuffer(draft.inputs()[indices[0]], workspace.mask);
        workspace.last_mask = workspace.mask;
        workspace.mask_ready = true;
        ++workspace.profile.mask_writes;
        cache.mask_fill_bytes += workspace.mask.size() * sizeof(float);
      }
      if (indices.size() > 1 && !workspace.scale_ready) {
        workspace.scale.assign(workspace.mask.size(), 1.0f / std::sqrt(float(geometry.head_dim)));
        dflash::fillFloatBuffer(draft.inputs()[indices[1]], workspace.scale);
        workspace.scale_ready = true;
        ++workspace.profile.scale_writes;
        cache.mask_fill_bytes += workspace.scale.size() * sizeof(float);
      }
    }
  }
  workspace.profile.mask_ms += elapsedMs(mask_start, Clock::now());
  if (workspace.optimize_inputs && std::getenv("XBLAST_VALIDATE_INPUTS")) {
    std::vector<size_t> indices = draft.binding().full_rope_inputs;
    indices.insert(indices.end(), draft.binding().q_rope_inputs.begin(), draft.binding().q_rope_inputs.end());
    indices.insert(indices.end(), draft.binding().mask_scale_inputs.begin(), draft.binding().mask_scale_inputs.end());
    std::vector<std::vector<uint8_t>> optimized;
    for (size_t index : indices) optimized.emplace_back(draft.inputs()[index].host.begin(), draft.inputs()[index].host.end());
    dflash::fillDraftRopeInputs(draft.inputs(), draft.binding(), start, count, geometry);
    fillDraftCacheMaskScale(draft, cache, count, include_noise, geometry);
    for (size_t tensor = 0; tensor < indices.size(); ++tensor) {
      const auto& buffer = draft.inputs()[indices[tensor]];
      if (std::memcmp(buffer.host.data(), optimized[tensor].data(), buffer.host.size()) != 0) {
        throw std::runtime_error("Metadata differs from reference: " + buffer.desc.name);
      }
    }
  }
}

}

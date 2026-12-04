#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

#include "dflash/kv_cache.hpp"

void append(dflash::KvCacheManager<uint16_t>& cache, int position, uint16_t value) {
  auto& layer = cache.layers().at(0);
  for (size_t index = 0; index < layer.key_out.size(); ++index) layer.key_out.data()[index] = value + index;
  for (size_t index = 0; index < layer.value_out.size(); ++index) layer.value_out.data()[index] = value + index;
  cache.update(1, position, 1);
}

std::vector<uint16_t> state(const dflash::KvCacheManager<uint16_t>& cache) {
  const auto& layer = cache.layers().at(0);
  std::vector<uint16_t> result(layer.key_in.data(), layer.key_in.data() + layer.key_in.size());
  result.insert(result.end(), layer.value_in.data(), layer.value_in.data() + layer.value_in.size());
  return result;
}

int main() {
  for (const bool ring : {false, true}) {
    dflash::AotModelConfig config;
    config.context_len = 8;
    config.max_cache_len = 8;
    config.max_ar_len = 1;
    config.num_layers = 1;
    config.num_heads = 1;
    config.head_dim = 2;
    dflash::KvCacheManager<uint16_t> draft(config);
    draft.init(1);
    if (ring) draft.enableRing(0);
    for (int position = 0; position < 7; ++position) append(draft, position, 10 * position);
    auto reference = draft;
    append(reference, 7, 80);
    append(draft, 7, 80);
    auto accepted = draft;
    append(draft, 8, 90);
    append(draft, 9, 100);
    assert(state(accepted) == state(reference));
    assert(state(draft) != state(reference));
    draft = std::move(accepted);
    assert(state(draft) == state(reference));
    append(draft, 8, 110);
    append(reference, 8, 110);
    assert(state(draft) == state(reference));
    for (int position = 9; position < 25; ++position) {
      const auto before = state(draft);
      const auto undo = draft.checkpointSingleAppend(position);
      append(draft, position, 300 + position);
      draft.rollbackSingleAppend(undo);
      assert(state(draft) == before);
      append(draft, position, 200 + position);
    }
    // Rejected suffixes cross the ring boundary; the next accepted append
    // must match a cache which never saw that rejected suffix.
    for (int start = 0; start < 18; ++start) {
      for (int accepted_count = 0; accepted_count <= 3; ++accepted_count) {
        dflash::KvCacheManager<uint16_t> trial(config);
        trial.init(1);
        if (ring) trial.enableRing(0);
        for (int position = 0; position < start; ++position) append(trial, position, 10 * position);
        auto expected = trial;
        std::vector<dflash::KvCacheManager<uint16_t>::SingleAppendUndo> undo;
        for (int index = 0; index < 3; ++index) {
          undo.push_back(trial.checkpointSingleAppend(start + index));
          append(trial, start + index, 500 + index);
          if (index < accepted_count) append(expected, start + index, 500 + index);
        }
        for (int index = 2; index >= accepted_count; --index) trial.rollbackSingleAppend(undo[index]);
        assert(state(trial) == state(expected));
        assert(trial.shiftBytes() == expected.shiftBytes());
        assert(trial.deltaCommitBytes() == expected.deltaCommitBytes());
        append(trial, start + accepted_count, 900);
        append(expected, start + accepted_count, 900);
        assert(state(trial) == state(expected));
      }
    }
  }
  std::cout << "Owned-cache and single-row undo pass linear and ring overflow cases\n";
}

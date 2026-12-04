#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>
#include "dflash/kv_cache.hpp"

int main() {
  dflash::AotModelConfig config;
  config.context_len = 16;
  config.max_cache_len = 15;
  config.max_ar_len = 1;
  config.num_layers = 2;
  config.num_heads = 2;
  config.head_dim = 4;
  for (bool ring : {false, true}) {
    dflash::KvCacheManager<uint16_t> cache(config);
    cache.init(1);
    if (ring) cache.enableRing(0);
    for (int position = 0; position < 30; ++position) {
      for (auto& layer : cache.layers()) {
        std::fill_n(layer.key_out.data(), layer.key_out.size(), uint16_t(position + 1));
        std::fill_n(layer.value_out.data(), layer.value_out.size(), uint16_t(position + 101));
      }
      cache.update(1, position, 1);
    }
    const auto saved = cache.snapshot();
    assert(saved.bytes == size_t(2 * 2 * 4 * 15 * 2 * 2));
    for (auto& layer : cache.layers()) std::fill_n(layer.key_in.data(), layer.key_in.size(), 999);
    cache.restore(saved);
    for (size_t layer = 0; layer < cache.layers().size(); ++layer) {
      assert(std::equal(saved.keys[layer].begin(), saved.keys[layer].end(), cache.layers()[layer].key_in.data()));
      assert(std::equal(saved.values[layer].begin(), saved.values[layer].end(), cache.layers()[layer].value_in.data()));
    }
    assert(cache.ringEnabled() == ring);
    if (ring) assert(cache.window().committedEnd() == 30);
  }
  dflash::KvStorage<uint16_t> storage;
  storage.assign(12, 7);
  std::vector<uint16_t> external(8);
  storage.bindExternal(external.data(), external.size());
  storage.own(16);
  assert(storage.size() == 16 && !storage.aliases(external.data()));
  assert(storage.data()[7] == 7 && storage.data()[8] == 0);
  dflash::KvCacheManager<uint16_t> linear(config);
  linear.init(1);
  for (auto& layer : linear.layers()) {
    for (size_t index = 0; index < layer.key_in.size(); ++index) {
      layer.key_in.data()[index] = index + 1;
      layer.value_in.data()[index] = index + 101;
    }
  }
  const auto compact = linear.snapshot(5);
  dflash::KvCacheManager<uint16_t> restored(config);
  restored.init(1);
  restored.restore(compact);
  assert(compact.bytes == size_t(2 * 2 * 4 * 5 * 2 * 2));
  for (size_t layer = 0; layer < linear.layers().size(); ++layer) {
    for (int lane = 0; lane < 8; ++lane) {
      for (int row = 0; row < 5; ++row) {
        assert(linear.layers()[layer].key_in.data()[lane * 15 + row] == restored.layers()[layer].key_in.data()[lane * 15 + row]);
      }
    }
    for (int head = 0; head < 2; ++head) {
      for (int index = 0; index < 20; ++index) {
        assert(linear.layers()[layer].value_in.data()[head * 60 + index] == restored.layers()[layer].value_in.data()[head * 60 + index]);
      }
    }
  }
  config.max_cache_len = 16;
  dflash::KvCacheManager<uint16_t> shared(config);
  std::vector<std::vector<uint16_t>> shared_inputs(4, std::vector<uint16_t>(8 * 15, 999));
  for (size_t layer = 0; layer < shared.layers().size(); ++layer) {
    shared.layers()[layer].key_in.bindExternal(shared_inputs[2 * layer].data(), 8 * 15, false);
    shared.layers()[layer].value_in.bindExternal(shared_inputs[2 * layer + 1].data(), 8 * 15, false);
  }
  assert(shared.initBoundInputs(1) == 4 * 8 * 15 * sizeof(uint16_t));
  shared.restore(compact, 3);
  for (size_t layer = 0; layer < shared.layers().size(); ++layer) {
    assert(shared.layers()[layer].key_in.aliases(shared_inputs[2 * layer].data()));
    assert(shared.layers()[layer].value_in.aliases(shared_inputs[2 * layer + 1].data()));
    for (int lane = 0; lane < 8; ++lane) {
      for (int row = 0; row < 15; ++row) {
        const int index = lane * 15 + row;
        assert(shared_inputs[2 * layer][index] == (row < 3 ? index + 1 : 0));
      }
    }
    for (int head = 0; head < 2; ++head) {
      for (int element = 0; element < 60; ++element) {
        const int index = head * 60 + element;
        assert(shared_inputs[2 * layer + 1][index] == (element < 3 * 4 ? index + 101 : 0));
      }
    }
  }

  config.max_ar_len = 4;
  config.max_cache_len = 12;
  dflash::KvCacheManager<uint16_t> moving(config), circular(config);
  moving.init(4);
  circular.init(4);
  circular.enableRing(0);
  int committed = 0;
  for (int round = 0; round < 100; ++round) {
    const int count = 1 + (round * 7) % 4;
    for (size_t layer = 0; layer < moving.layers().size(); ++layer) {
      for (int head = 0; head < config.num_heads; ++head) {
        for (int row = 0; row < 4; ++row) {
          for (int dimension = 0; dimension < config.head_dim; ++dimension) {
            const uint16_t key = uint16_t(1000 * layer + 100 * head + 10 * dimension + committed + row);
            const uint16_t value = uint16_t(3000 * layer + 200 * head + 20 * dimension + committed + row);
            const int key_index = (head * config.head_dim + dimension) * 4 + row;
            const int value_index = (head * 4 + row) * config.head_dim + dimension;
            moving.layers()[layer].key_out.data()[key_index] = key;
            circular.layers()[layer].key_out.data()[key_index] = key;
            moving.layers()[layer].value_out.data()[value_index] = value;
            circular.layers()[layer].value_out.data()[value_index] = value;
          }
        }
      }
    }
    moving.update(4, committed, count);
    circular.update(4, committed, count);
    committed += count;
    const int valid = std::min(committed, 12);
    const int origin = std::max(0, committed - 12);
    for (size_t layer = 0; layer < moving.layers().size(); ++layer) {
      for (int head = 0; head < config.num_heads; ++head) {
        for (int row = 0; row < valid; ++row) {
          const int slot = (origin + row) % 12;
          for (int dimension = 0; dimension < config.head_dim; ++dimension) {
            assert(moving.layers()[layer].key_in.data()[(head * config.head_dim + dimension) * 12 + row] ==
                   circular.layers()[layer].key_in.data()[(head * config.head_dim + dimension) * 12 + slot]);
            assert(moving.layers()[layer].value_in.data()[(head * 12 + row) * config.head_dim + dimension] ==
                   circular.layers()[layer].value_in.data()[(head * 12 + slot) * config.head_dim + dimension]);
          }
        }
      }
    }
  }
  std::cout << "Snapshot, external storage, and variable-length ring/linear logical KV equivalence pass\n";
}

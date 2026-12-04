#include <algorithm>
#include <cassert>
#include <iostream>
#include "dflash/kv_cache.hpp"

int main() {
  for (bool ring : {false, true}) {
    dflash::AotModelConfig config;
    config.context_len = 16;
    config.max_cache_len = 12;
    config.max_ar_len = 4;
    config.num_layers = 2;
    config.num_heads = 2;
    config.head_dim = 3;
    dflash::KvCacheManager<uint16_t> reference(config), switched(config);
    reference.init(4);
    switched.init(4);
    if (ring) {
      reference.enableRing(0);
      switched.enableRing(0);
    }
    for (int position = 0; position < 40; ++position) {
      const int width = position >= 7 && position < 27 ? 1 : 4;
      switched.switchDecodeWidth(width, 12);
      for (auto* cache : {&reference, &switched}) {
        const int active = cache == &reference ? 4 : width;
        for (auto& layer : cache->layers()) {
          for (int lane = 0; lane < 6; ++lane) {
            layer.key_out.data()[lane * active] = uint16_t(100 * position + lane);
          }
          for (int head = 0; head < 2; ++head) {
            for (int channel = 0; channel < 3; ++channel) {
              layer.value_out.data()[head * active * 3 + channel] = uint16_t(100 * position + head * 3 + channel);
            }
          }
        }
        cache->update(active, position, 1);
      }
      const auto expected = reference.snapshot();
      const auto actual = switched.snapshot();
      assert(expected.keys == actual.keys && expected.values == actual.values);
      assert(reference.visibleTokens(position + 1) == switched.visibleTokens(position + 1));
    }
    bool rejected = false;
    try { switched.switchDecodeWidth(1, 13); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
  }
  std::cout << "S4/S1 width changes preserve ring/linear KV through wrap; capacity mismatches rejected\n";
}

#include "dflash/kv_cache.hpp"

#include <cassert>
#include <cstdint>

namespace {

dflash::AotModelConfig config() {
  dflash::AotModelConfig cfg;
  cfg.context_len = 8;
  cfg.max_cache_len = 6;
  cfg.max_ar_len = 2;
  cfg.num_layers = 1;
  cfg.num_heads = 1;
  cfg.head_dim = 2;
  return cfg;
}

void fillOutputs(dflash::KvCacheManager<uint16_t>& cache) {
  auto& layer = cache.layers()[0];
  layer.key_out.data()[0] = 10;
  layer.key_out.data()[1] = 11;
  layer.key_out.data()[2] = 20;
  layer.key_out.data()[3] = 21;
  layer.value_out.data()[0] = 30;
  layer.value_out.data()[1] = 31;
  layer.value_out.data()[2] = 40;
  layer.value_out.data()[3] = 41;
}

}  // namespace

int main() {
  dflash::KvCacheManager<uint16_t> ring(config());
  ring.init(2);
  ring.enableRing(5);
  fillOutputs(ring);
  ring.update(2, 5, 2);
  assert(ring.window().origin() == 1);
  assert(ring.window().committedEnd() == 7);
  assert(ring.window().writeCursor() == 1);
  const auto& ring_layer = ring.layers()[0];
  assert(ring_layer.key_in.data()[5] == 10);
  assert(ring_layer.key_in.data()[0] == 11);
  assert(ring_layer.key_in.data()[6 + 5] == 20);
  assert(ring_layer.key_in.data()[6] == 21);
  assert(ring_layer.value_in.data()[5 * 2] == 30);
  assert(ring_layer.value_in.data()[5 * 2 + 1] == 31);
  assert(ring_layer.value_in.data()[0] == 40);
  assert(ring_layer.value_in.data()[1] == 41);
  assert(ring.shiftBytes() == 0);

  fillOutputs(ring);
  ring.update(2, 7, 1, {false, true});
  assert(ring.layers()[0].key_in.data()[1] == 11);
  assert(ring.layers()[0].key_in.data()[6 + 1] == 21);
  assert(ring.layers()[0].value_in.data()[2] == 40);
  assert(ring.layers()[0].value_in.data()[3] == 41);

  dflash::KvCacheManager<uint16_t> linear(config());
  linear.init(2);
  auto& linear_layer = linear.layers()[0];
  for (int lane = 0; lane < 2; ++lane) {
    for (int row = 0; row < 6; ++row) {
      linear_layer.key_in.data()[lane * 6 + row] = static_cast<uint16_t>(lane * 100 + row);
    }
  }
  for (int row = 0; row < 6; ++row) {
    linear_layer.value_in.data()[row * 2] = static_cast<uint16_t>(row * 10);
    linear_layer.value_in.data()[row * 2 + 1] = static_cast<uint16_t>(row * 10 + 1);
  }
  fillOutputs(linear);
  linear.update(2, 6, 2);
  assert(linear_layer.key_in.data()[0] == 2);
  assert(linear_layer.key_in.data()[3] == 5);
  assert(linear_layer.key_in.data()[4] == 10);
  assert(linear_layer.key_in.data()[5] == 11);
  assert(linear_layer.value_in.data()[0] == 20);
  assert(linear_layer.value_in.data()[6] == 50);
  assert(linear_layer.value_in.data()[8] == 30);
  assert(linear_layer.value_in.data()[9] == 31);
  assert(linear.shiftBytes() > 0);
  return 0;
}

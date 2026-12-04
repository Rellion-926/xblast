#include "dflash/kv_window.hpp"

#include <cassert>
#include <stdexcept>

int main() {
  dflash::KvWindowState window(8);
  window.reset(10);

  auto first = window.planAppend(3);
  assert(first.segment_count == 1);
  assert(first.segments[0].dst_row == 0);
  assert(first.segments[0].count == 3);
  assert(first.evicted_count == 0);
  window.apply(first);
  assert(window.validTokens() == 3);
  assert(window.writeCursor() == 3);
  assert(window.origin() == 10);
  assert(window.committedEnd() == 13);

  auto exact = window.planAppend(5);
  assert(exact.segment_count == 1);
  assert(exact.segments[0].dst_row == 3);
  assert(exact.segments[0].count == 5);
  assert(exact.evicted_count == 0);
  window.apply(exact);
  assert(window.validTokens() == 8);
  assert(window.writeCursor() == 0);
  assert(window.origin() == 10);
  assert(window.committedEnd() == 18);

  auto overwrite = window.planAppend(3);
  assert(overwrite.segment_count == 1);
  assert(overwrite.segments[0].dst_row == 0);
  assert(overwrite.evicted_count == 3);
  window.apply(overwrite);
  assert(window.writeCursor() == 3);
  assert(window.origin() == 13);
  assert(window.committedEnd() == 21);

  auto split = window.planAppend(7);
  assert(split.segment_count == 2);
  assert(split.segments[0].src_row == 0);
  assert(split.segments[0].dst_row == 3);
  assert(split.segments[0].count == 5);
  assert(split.segments[1].src_row == 5);
  assert(split.segments[1].dst_row == 0);
  assert(split.segments[1].count == 2);
  assert(split.evicted_count == 7);
  window.apply(split);
  assert(window.writeCursor() == 2);
  assert(window.origin() == 20);
  assert(window.committedEnd() == 28);
  assert(window.wrapCount() == 2);
  assert(window.evictedTokens() == 10);
  for (int i = 0; i < 8; ++i) assert(window.physicalSlotValid(i));

  window.reset(100);
  assert(window.validTokens() == 0);
  assert(window.writeCursor() == 0);
  assert(window.origin() == 100);
  assert(window.committedEnd() == 100);
  for (int i = 0; i < 8; ++i) assert(!window.physicalSlotValid(i));

  bool rejected = false;
  try {
    window.planAppend(9);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);

  window.adoptLinearPrefix(8, 200);
  assert(window.validTokens() == 8);
  assert(window.writeCursor() == 0);
  assert(window.origin() == 200);
  assert(window.committedEnd() == 208);
  assert(window.wrapCount() == 0);

  return 0;
}

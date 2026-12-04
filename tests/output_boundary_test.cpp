#include <cassert>
#include "dflash/output_boundary.hpp"

int main() {
  using dflash::committedOutputCount;
  assert(committedOutputCount({151645, 7, 8}, 3, 3, true) == 1);
  assert(committedOutputCount({5, 151643, 8}, 3, 3, true) == 2);
  assert(committedOutputCount({5, 151643, 8}, 1, 3, true) == 1);
  assert(committedOutputCount({5, 151643, 8}, 3, 1, true) == 1);
  assert(committedOutputCount({5, 151643, 8}, 3, 3, false) == 3);
  assert(committedOutputCount({5, 6, 8}, 3, 0, true) == 0);
  assert(committedOutputCount({5, 6, 8}, 3, 2, true) == 2);
}

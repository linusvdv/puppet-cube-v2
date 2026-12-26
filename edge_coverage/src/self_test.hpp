#pragma once

#include <cstdint>

namespace edgecov {

// the small case validation (doc section 7 check 4): X' at corner distance
// 3, slack 2 (5-move walks). Fully enumerates all 5-move walks, checks the
// integer identity C[solved][2] == #paths, then samples `samples` walks
// through the SAME gpu walk code and compares the end state distributions
// (bucketed by exact path count). mode: kModeRows16 / kModeRows32 /
// kModeNaive. filter_dup: enumerate only the duplicate-rotation-free paths
// (the clean measure), check F[solved][2] == #clean paths, and run the
// alias sampler on the filtered tables.
int RunSelfTest(int mode, uint64_t samples, bool filter_dup = false);

}  // namespace edgecov

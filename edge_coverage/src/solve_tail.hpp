#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "prep.hpp"

namespace edgecov {

struct TailResult {
    uint64_t solved = 0;
    uint64_t candidates = 0;  // hub mode: the derived, deduped candidates
    int max_depth = -1;
    uint64_t histogram[64] = {};
};

// Solves a walk run's tail (the few remaining unhit positions) in-process,
// making edge_cov the single end-to-end executable: walk -> sync -> when
// the unhit count drops below --solve_tail, stop and solve exactly.
//
// Direct mode (X at corner distance >= 27): every unhit idx is a state of
// X's own slot - solved as-is.
//
// Hub mode (X at distance < 27, e.g. the 26-hubs): every unhit hub state
// is mapped through each legal corner path of length <= 31 - walk_len to
// the distance-27 targets and the derived candidates are solved, deduped
// by (target, idx). This is a superset of edge_search's --hub candidate
// set (that one filters candidates witnessed through another path via
// bitmap lookups; at tail scale - <= a few hundred - the extra solves are
// cheaper than keeping the bitmap alive), so it is complete: every
// non-witnessed target state has ALL its path preimages unhit, in
// particular the paths[0] one, and therefore IS in the candidate set.
//
// solver_args: the passthrough options edge_cov did not recognize (they
// go to the solver's Settings - --tb_depth, --tt_size, -t, ...; --tt_size
// defaults to 2000, the deep-solve profile).
TailResult RunSolveTail(const Prep& prep, int walk_len, int region_div,
                        const std::vector<uint64_t>& unhit,
                        const std::vector<std::string>& solver_args,
                        const char* argv0, const std::string& out_path);

}  // namespace edgecov

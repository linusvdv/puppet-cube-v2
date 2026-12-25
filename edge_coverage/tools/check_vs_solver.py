#!/usr/bin/env python3
"""Validates edge_cov walk dumps against the actual solver (puppetpy).

Replays every dumped walk's move list through puppetpy.state_after_moves,
decodes the solver's 6 edge pair cfgs into the piece level e[piece] =
2*slot + marker and compares the final corner state, the edges, the
encoded edge state id and the permutation parity against the dump.

Usage (from the repo root, with the solver venv active):
    python3 edge_coverage/tools/check_vs_solver.py \
        --dump <file from --dump_walks> [--descent <file from --dump_descent>] \
        [--module_path build_cont] [--root_path /path/to/puppet-cube-v2] \
        [--permute] [--x_slot 1922819] [--x_sym 0]
"""

import argparse
import struct
import sys

# WalkRecord: moves[34], e[12], pad2, slot(u32), sym(u8), s(u8), parity(u8),
# reserved(u8), reserved2(u32), pad4, idx(u64)
REC = struct.Struct('<34B 12B 2x I B B B B I 4x Q')
WALK_LEN = 31

# cube.hpp kProbes: the fixed perfect matching over the 12 edges (probe j
# tracks the pair kProbes[j])
K_PROBES = [(0, 8), (1, 2), (3, 11), (4, 5), (6, 7), (9, 10)]

# N = 12! * 2^12 / 4
N_EDGES_STATES = 479001600 * 1024
PERMUTE_MUL = 15485863


def unpack_pair(cfg):
    """cube.hpp UnpackPair: cfg -> (s1, o1, s2, o2)."""
    v = cfg >> 1
    a = v // 11
    b = v - a * 11
    s1 = a >> 1
    o1 = a & 1
    s2 = b + (1 if b >= s1 else 0)
    o2 = cfg & 1
    return s1, o1, s2, o2


def encode_edges(e):
    """common.hpp EncodeEdges -> (idx, permutation parity)."""
    r = 0
    used = 0
    ori = 0
    digits = 0
    for i in range(12):
        p = e[i] >> 1
        below = used & ((1 << p) - 1)
        d = p - below.bit_count()
        r = r * (12 - i) + d
        digits += d
        used |= 1 << p
        if i < 11:
            ori |= (e[i] & 1) << i
    return (r >> 1) << 11 | ori, digits & 1


def pairs_to_e(pairs):
    """decodes the solver's 6 pair cfgs into e[piece] = 2*slot + marker."""
    e = [None] * 12
    for j, (pa, pb) in enumerate(K_PROBES):
        s1, o1, s2, o2 = unpack_pair(pairs[j])
        e[pa] = 2 * s1 + o1
        e[pb] = 2 * s2 + o2
    assert all(v is not None for v in e)
    return e


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dump', required=True)
    parser.add_argument('--descent', default=None)
    parser.add_argument('--module_path', default=None)
    parser.add_argument('--root_path', default=None)
    parser.add_argument('--permute', action='store_true')
    parser.add_argument('--x_slot', type=int, default=1922819)
    parser.add_argument('--x_sym', type=int, default=0)
    args = parser.parse_args()

    # locate the puppetpy module (build_cont then build, like the gui)
    import glob
    import importlib.util
    roots = [args.module_path] if args.module_path else ['build_cont', 'build']
    module = None
    for root in roots:
        for path in sorted(glob.glob(f'{root}/puppetpy*.so')):
            try:
                spec = importlib.util.spec_from_file_location('puppetpy', path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                print(f'loaded puppetpy from {path}')
                break
            except ImportError:
                continue
        if module is not None:
            break
    if module is None:
        print('puppetpy module not found - pass --module_path', file=sys.stderr)
        return 1

    root = args.root_path or '/workspace/'
    if not root.endswith('/'):
        root += '/'
    init_args = ['--root_path', root, '-l', 'error']
    print('initializing the solver (loads the full precomputation)...')
    module.initialize(init_args)

    # the walk dump
    with open(args.dump, 'rb') as f:
        data = f.read()
    assert len(data) % REC.size == 0, 'corrupt dump file'
    records = [REC.unpack_from(data, i) for i in range(0, len(data), REC.size)]
    print(f'validating {len(records)} walk records...')

    bad_corner = bad_e = bad_idx = bad_parity = bad_end = 0
    for rec in records:
        moves = list(rec[0:WALK_LEN])
        e_dump = list(rec[34:46])
        slot, sym, s, parity = rec[46], rec[47], rec[48], rec[49]
        idx_dump = rec[52]

        state = module.state_after_moves(moves)
        if state[0] != args.x_slot or state[1] != args.x_sym:
            bad_corner += 1
            continue
        if s != 0:
            bad_end += 1
        e_solver = pairs_to_e(state[2:8])
        if e_solver != e_dump:
            bad_e += 1
            continue
        idx, par = encode_edges(e_solver)
        if args.permute:
            idx = (idx * PERMUTE_MUL) % N_EDGES_STATES
        if idx != idx_dump:
            bad_idx += 1
        if par != parity:
            bad_parity += 1

    print(f'corner mismatches:   {bad_corner}')
    print(f'nonzero slack:       {bad_end}')
    print(f'edge mismatches:     {bad_e}')
    print(f'idx mismatches:      {bad_idx}')
    print(f'parity mismatches:   {bad_parity}')
    if bad_corner or bad_e or bad_idx or bad_parity or bad_end:
        print('FAILED', file=sys.stderr)
        return 1

    # the descent dump (optional): a shortest solved -> X corner path
    if args.descent is not None:
        reps = module.rotation_reps()
        name_to_idx = {rep.name: rep.index for rep in reps}
        with open(args.descent) as f:
            moves = [name_to_idx[line.strip()] for line in f if line.strip()]
        state = module.state_after_moves(moves)
        ok = state[0] == args.x_slot and state[1] == args.x_sym
        print(f'descent: {len(moves)} moves, ends at '
              f'(slot {state[0]}, sym {state[1]}) -> {"OK" if ok else "FAILED"}')
        if not ok:
            return 1

    print('ALL CHECKS PASSED')
    return 0


if __name__ == '__main__':
    sys.exit(main())

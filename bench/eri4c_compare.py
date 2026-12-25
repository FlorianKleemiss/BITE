#!/usr/bin/env python3
"""Compare two block dumps of bite_bench's eri4c suite (BITE_BENCH_ERI4C_DUMP), block by block.

usage: eri4c_compare.py <old.bin> <new.bin>
A dump is a sequence of (int32 nab, int32 ncd, nab*ncd float64) records. Prints the number of blocks, how many are
bit-identical (memcmp), and the largest max|a - b| / max|a| over the blocks (blocks with max|a| == 0 count by
max|b|). Exit status 1 if the dumps do not have the same block structure.
"""
import struct
import sys


def blocks(path):
    data = open(path, "rb").read()
    i = 0
    while i < len(data):
        nab, ncd = struct.unpack_from("<ii", data, i)
        i += 8
        n = nab * ncd
        yield (nab, ncd), data[i:i + 8 * n]
        i += 8 * n


def main():
    a = list(blocks(sys.argv[1]))
    b = list(blocks(sys.argv[2]))
    if len(a) != len(b) or any(x[0] != y[0] for x, y in zip(a, b)):
        print(f"structure differs: {len(a)} vs {len(b)} blocks")
        return 1
    same = 0
    worst = 0.0
    worst_i = -1
    for k, ((dim, da), (_, db)) in enumerate(zip(a, b)):
        if da == db:
            same += 1
            continue
        n = dim[0] * dim[1]
        va = struct.unpack(f"<{n}d", da)
        vb = struct.unpack(f"<{n}d", db)
        ma = max(abs(x) for x in va)
        d = max(abs(x - y) for x, y in zip(va, vb))
        rel = d / ma if ma > 0 else max(abs(y) for y in vb)
        if rel > worst:
            worst, worst_i = rel, k
    print(f"{len(a)} blocks, {same} bit-identical, max |a-b|/max|a| = {worst:.3e}" +
          (f" (block {worst_i})" if worst_i >= 0 else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())

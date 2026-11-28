"""Our own exact minimum-weight perfect matching for small syndromes, used to EXPLAIN MWPM in the game.

Same graph as qec.greedy (checks are nodes, each qubit an edge, a virtual boundary node), Dijkstra
distances between all nodes, then a bitmask DP over the set of lit checks S:

    M({})  = 0
    M(S)   = min( D(i, boundary) + M(S - {i}),
                  min_j D(i, j) + M(S - {i, j}) )        i = lowest element of S

O(2^k k) for k lit checks; fine up to ~16. PyMatching (Blossom) stays the production decoder; this one
returns the pairs and their costs so the player can see why MWPM chose what it chose.
"""
from functools import lru_cache
import numpy as np
from .greedy import GreedyDecoder


def exact_matching(D, defects, boundary):
    """D: all-pairs distances (boundary node index `boundary`). Returns (pairs, cost); pair (a, -1) = boundary."""
    k = len(defects)
    assert k <= 16, 'bitmask DP is for small syndromes'

    @lru_cache(None)
    def M(mask):
        if mask == 0:
            return 0.0, ()
        i = (mask & -mask).bit_length() - 1
        rest = mask & ~(1 << i)
        c, pr = M(rest)
        best = (D[defects[i], boundary] + c, ((defects[i], -1),) + pr)
        for j in range(i + 1, k):
            if rest >> j & 1:
                c, pr = M(rest & ~(1 << j))
                cand = D[defects[i], defects[j]] + c
                if cand < best[0]:
                    best = (cand, ((defects[i], defects[j]),) + pr)
        return best

    cost, pairs = M((1 << k) - 1)
    return list(pairs), float(cost)


def explain(code, syndrome, decs=None):
    """Pairs in global stabilizer indices for both graphs, and the total weight (number of flips)."""
    gx, gz = decs or (GreedyDecoder(code.Hx), GreedyDecoder(code.Hz))
    out, total = {}, 0.0
    for key, g, ids in (('z', gz, code.z_ids), ('x', gx, code.x_ids)):   # z: Z-checks (X errors), x: X-checks
        s = syndrome[ids]
        defects = list(np.flatnonzero(s))
        pairs, cost = exact_matching(g.D, defects, g.m)
        out[key] = [[int(ids[a]), int(ids[b]) if b >= 0 else -1] for a, b in pairs]
        total += cost
    out['w'] = total
    return out


if __name__ == '__main__':
    import pymatching
    from qec.code import SurfaceCode
    rng = np.random.default_rng(12)
    for d in (3, 5, 7):
        c = SurfaceCode(d)
        mz = pymatching.Matching.from_check_matrix(c.Hz)
        g = GreedyDecoder(c.Hz)
        n_ok = 0
        for _ in range(400):
            ex = (rng.random(c.n) < .08).astype(np.uint8)
            s = c.Hz @ ex % 2
            defects = list(np.flatnonzero(s))
            if len(defects) > 14:
                continue
            _, cost = exact_matching(g.D, defects, g.m)
            assert cost == mz.decode(s).sum(), (cost, mz.decode(s).sum())   # same optimum as Blossom
            n_ok += 1
        print(f'd={d}: our DP matching cost == PyMatching weight on {n_ok} syndromes')
    print('matching ok')

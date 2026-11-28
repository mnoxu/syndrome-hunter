"""Exact maximum-likelihood decoding by brute-force enumeration of the stabilizer group.

MWPM returns the *lightest* correction. ML returns the most likely *logical class*: it sums the
probability of every error that differs from a candidate by a stabilizer. The gap between them is
the room a smart human (or better decoder) has to beat MWPM.

ponytail: brute force, 2^(#stabilizers in play). Fine for d=3 (all noise) and d=5 X-only (4096);
a tensor-network contraction is the upgrade path for d=5 depolarizing (2^24).
"""
import itertools
import numpy as np


def _span(H):
    """All GF(2) combinations of the rows of H, shape (2^rows, n)."""
    coeffs = np.array(list(itertools.product((0, 1), repeat=H.shape[0])), dtype=np.uint8)
    return coeffs @ H % 2


def ml_x(code, cx, p):
    """X-only iid noise: given any correction cx matching the Z-syndrome, return the ML correction."""
    G = _span(code.Hx)       # X stabilizers: X errors that differ by these are equivalent
    best, best_w = None, -1
    for cand in (cx, cx ^ code.XL):
        wt = ((cand ^ G).sum(1))
        w = np.sum(p ** wt * (1 - p) ** (code.n - wt))
        if w > best_w:
            best, best_w = cand, w
    return best


def ml_dep(code, cx, cz, p):
    """Depolarizing noise (X, Y, Z each p/3): joint ML over X and Z parts, keeps Y correlations."""
    GX, GZ = _span(code.Hx), _span(code.Hz)   # X-type and Z-type stabilizer group elements
    best, best_w = None, -1
    for lx, lz in itertools.product((0, 1), repeat=2):
        bx = cx ^ (code.XL if lx else 0)
        bz = cz ^ (code.ZL if lz else 0)
        ex = (bx ^ GX)[:, None, :]            # (|GX|, 1, n)
        ez = (bz ^ GZ)[None, :, :]            # (1, |GZ|, n)
        wt = (ex | ez).sum(2)                 # Pauli weight: X, Y and Z all count once
        w = np.sum((p / 3) ** wt * (1 - p) ** (code.n - wt))
        if w > best_w:
            best, best_w = (bx, bz), w
    return best


if __name__ == '__main__':
    from qec.code import SurfaceCode
    from qec.sim import mwpm_correct
    c = SurfaceCode(3)
    rng = np.random.default_rng(0)
    # ML never does worse than MWPM on average, and agrees with it on weight-1 errors
    for q in range(c.n):
        e = np.zeros(c.n, np.uint8); e[q] = 1
        cx, cz = mwpm_correct(c, c.syndrome(e, 0 * e))
        assert not c.logical_failure(e ^ ml_x(c, cx, 0.05), 0 * e)
        mx, mz = ml_dep(c, cx, cz, 0.05)
        assert not c.logical_failure(e ^ mx, mz)
    # a Y error: MWPM sees X and Z parts separately but still fixes it; ML must too
    e = np.zeros(c.n, np.uint8); e[4] = 1
    cx, cz = mwpm_correct(c, c.syndrome(e, e))
    mx, mz = ml_dep(c, cx, cz, 0.1)
    assert not c.logical_failure(e ^ mx, e ^ mz)
    print('ml ok')

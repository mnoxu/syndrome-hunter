"""Syndrome-space dynamic programming: the exact joint distribution P(syndrome, logical class).

Instead of enumerating every error (2^n, or 4^n with Y), we push probability mass through a table
indexed by (syndrome bits, logical bits), one qubit at a time:

    F_i(u) = sum_a P_i(a) F_{i-1}(u xor v_{i,a})        a in {I, X, (Y, Z)}

where v_{i,a} is the syndrome-and-logical signature of Pauli a on qubit i. The table has
2^(#checks + #logicals) entries, so the cost is O(n 2^(m+k)) instead of O(2^n): exact for d=3 with
depolarizing noise (1024 states) and for d=3..7 with bit-flip noise (up to 2^25 states).

The same table gives exact logical error rates with no Monte Carlo at all:
    optimal decoder:  p_L = 1 - sum_s max_b F(s, b)
    any decoder D:    p_L = 1 - sum_s F(s, D(s))          (decode every syndrome once)
The XOR with a fixed mask is a flip along the bit-axes of a (2,2,...,2) view, so no index arrays.
"""
import itertools
import numpy as np


def _flip(T, mask, nbits):
    """T viewed as (2,)*nbits with bit j on axis nbits-1-j; return T[u ^ mask] as a view."""
    axes = tuple(nbits - 1 - j for j in range(nbits) if mask >> j & 1)
    return np.flip(T, axes) if axes else T


def _col_mask(H, i, offset=0):
    return sum(1 << (offset + j) for j in np.flatnonzero(H[:, i]))


def table_x(code, p, dtype=np.float64):
    """Bit-flip noise (p scalar or per qubit). Index = Z-syndrome bits (low) + logical-X bit (top)."""
    m = code.Hz.shape[0]
    nb = m + 1
    p = np.broadcast_to(np.asarray(p, float), (code.n,))
    F = np.zeros((2,) * nb, dtype); F[(0,) * nb] = 1.0
    for i in range(code.n):
        mask = _col_mask(code.Hz, i) | (int(code.ZL[i]) << m)
        F = (1 - p[i]) * F + p[i] * _flip(F, mask, nb)
    return F.reshape(2, 1 << m).T          # [syndrome, logical bit]


def table_dep(code, p):
    """Depolarizing noise. Index bits: Z-syndrome (detects X) | X-syndrome << mz | bX << (mz+mx) | bZ << (mz+mx+1)."""
    mz, mx = code.Hz.shape[0], code.Hx.shape[0]
    nb = mz + mx + 2
    F = np.zeros((2,) * nb); F[(0,) * nb] = 1.0
    for i in range(code.n):
        vx = _col_mask(code.Hz, i) | (int(code.ZL[i]) << (mz + mx))           # X on qubit i
        vz = _col_mask(code.Hx, i, mz) | (int(code.XL[i]) << (mz + mx + 1))   # Z on qubit i
        F = (1 - p) * F + p / 3 * (_flip(F, vx, nb) + _flip(F, vz, nb) + _flip(F, vx ^ vz, nb))
    return F.reshape(4, 1 << (mz + mx)).T  # [syndrome, class] with class = bX + 2*bZ


def min_weight_logical(H, L):
    """Code distance for one Pauli type, by the same recursion in the (min, +) semiring:
    G_i(u) = min(G_{i-1}(u), G_{i-1}(u xor v_i) + 1). Returns the weight of the lightest operator with
    zero syndrome under H that flips the logical L, i.e. the lightest undetectable logical error."""
    m, n = H.shape
    nb = m + 1
    G = np.full((2,) * nb, 255, np.uint8); G[(0,) * nb] = 0
    for i in range(n):
        mask = _col_mask(H, i) | (int(L[i]) << m)
        G = np.minimum(G, np.minimum(_flip(G, mask, nb), 254) + 1)
    return int(G.reshape(2, 1 << m)[1, 0])


def syndrome_bits(s):
    """Rows of 0/1 syndromes -> integer index, bit j = s[j]."""
    s = np.atleast_2d(s)
    return (s.astype(np.int64) << np.arange(s.shape[1])).sum(1)


def all_syndromes(m):
    return ((np.arange(1 << m)[:, None] >> np.arange(m)) & 1).astype(np.uint8)


def exact_rate(T, decide=None):
    """Logical error rate of the optimal decoder, or of `decide`: (syndromes) -> class index per syndrome."""
    if decide is None:
        return float(1 - T.max(1).sum())
    cls = decide(all_syndromes(int(np.log2(T.shape[0]))))
    return float(1 - T[np.arange(T.shape[0]), cls].sum())


if __name__ == '__main__':
    import pymatching
    from qec.code import SurfaceCode
    from qec.ml import posterior
    from qec.sim import mwpm_correct
    rng = np.random.default_rng(5)
    # 1. table_x against brute force over all 2^9 bit-flip patterns
    c = SurfaceCode(3)
    E = np.array(list(itertools.product((0, 1), repeat=9)), np.uint8)
    w = 0.1 ** E.sum(1) * 0.9 ** (9 - E.sum(1))
    T = table_x(c, 0.1)
    B = np.zeros_like(T)
    np.add.at(B, (syndrome_bits(E @ c.Hz.T % 2), E @ c.ZL % 2), w)
    assert np.allclose(T, B)
    # 2. table_dep agrees with the coset enumeration in qec.ml.posterior for random syndromes
    Td = table_dep(c, 0.12)
    for _ in range(20):
        ex = (rng.random(9) < .2).astype(np.uint8); ez = (rng.random(9) < .2).astype(np.uint8)
        cx, cz = mwpm_correct(c, c.syndrome(ex, ez))
        cls, _ = posterior(c, 'DEP', 0.12, cx, cz)
        s = np.concatenate([c.Hz @ ex % 2, c.Hx @ ez % 2])
        row = Td[syndrome_bits(s)[0]]
        b0 = (int(cx @ c.ZL % 2), int(cz @ c.XL % 2))              # class of the MWPM fix itself
        for (lx, lz), pr in cls.items():
            k = (b0[0] ^ lx) + 2 * (b0[1] ^ lz)
            assert np.isclose(pr, row[k] / row.sum())
    # 3. exact optimal X-noise rate matches Monte Carlo from scripts/ml_gap (d=5, p=0.06: ~0.040)
    print('d=5 bit-flip p=6%: exact ML p_L =', round(exact_rate(table_x(SurfaceCode(5), 0.06)), 5))
    print('dp ok')

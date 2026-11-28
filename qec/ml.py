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


def _w(E, p):
    """Probability of each row of E under independent flips; p is a scalar or one value per qubit."""
    p = np.broadcast_to(np.asarray(p, float), E.shape[-1:])
    return np.exp(E @ np.log(p) + (1 - E) @ np.log1p(-p))


def ml_x(code, cx, p):
    """X-only noise (p scalar or per qubit): given any correction cx matching the Z-syndrome, return the ML correction."""
    G = _span(code.Hx)       # X stabilizers: X errors that differ by these are equivalent
    best, best_w = None, -1
    for cand in (cx, cx ^ code.XL):
        w = _w(cand ^ G, p).sum()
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


def marginals_indep(c, p, G, L):
    """P(error on each qubit | syndrome) for one Pauli type with iid flips p.

    Every error consistent with the syndrome is c + g (+ L) for g in the stabilizer span G."""
    E = np.concatenate([c ^ G, c ^ L ^ G])
    w = _w(E, p)
    return w @ E / w.sum()


def marginals(code, noise, p, cx, cz):
    """(P(X part flipped), P(Z part flipped)) per qubit given the syndrome that (cx, cz) reproduces.

    Exact for X-only, independent X/Z, and depolarizing at d=3. For depolarizing at d>3 it treats the
    X and Z parts as independent with p_eff = 2p/3 (ignores Y correlations)."""
    z = np.zeros(code.n)
    GX, GZ = _span(code.Hx), _span(code.Hz)
    if noise in ('X', 'HOT'):            # HOT: X-only with one error probability per qubit
        return marginals_indep(cx, p, GX, code.XL), z
    if noise == 'XZ':
        return marginals_indep(cx, p, GX, code.XL), marginals_indep(cz, p, GZ, code.ZL)
    if code.d > 3:
        q = 2 * p / 3
        return marginals_indep(cx, q, GX, code.XL), marginals_indep(cz, q, GZ, code.ZL)
    ex = np.concatenate([cx ^ GX, cx ^ code.XL ^ GX])[:, None, :]   # all X parts
    ez = np.concatenate([cz ^ GZ, cz ^ code.ZL ^ GZ])[None, :, :]   # all Z parts
    wt = (ex | ez).sum(2)
    w = (p / 3) ** wt * (1 - p) ** (code.n - wt)
    W = w.sum()
    return (w.sum(1) @ ex[:, 0, :]) / W, (w.sum(0) @ ez[0]) / W


def posterior(code, noise, p, cx, cz, top=3):
    """Everything that could have happened, given the syndrome that (cx, cz) reproduces.

    Returns (classes, chains):
      classes: {(lx, lz): probability} where (lx, lz) says whether the truth differs from (cx, cz)
               by logical X / logical Z. Applying (cx, cz) is right with probability classes[(0, 0)].
      chains:  the `top` single most likely error configurations as (ex, ez, prob, (lx, lz)).
    Exact for X / HOT (X-only), XZ and depolarizing noise, as long as the enumeration fits (d=3 any, d=5 X-only).
    """
    GX, GZ = _span(code.Hx), _span(code.Hz)
    xs = [(cx ^ (code.XL if lx else 0) ^ GX, lx) for lx in (0, 1)]
    zs = [(cz ^ (code.ZL if lz else 0) ^ GZ, lz) for lz in (0, 1)] if noise not in ('X', 'HOT') else [(cz[None, :], 0)]
    blocks = []
    for EX, lx in xs:
        for EZ, lz in zs:
            ex = np.repeat(EX, len(EZ), 0); ez = np.tile(EZ, (len(EX), 1))
            if noise == 'DEP':
                wt = (ex | ez).sum(1)
                w = (p / 3) ** wt * (1 - p) ** (code.n - wt)
            elif noise == 'XZ':
                w = _w(ex, p) * _w(ez, p)
            else:
                w = _w(ex, p)
            blocks.append((ex, ez, w, (lx, lz)))
    W = sum(b[2].sum() for b in blocks)
    classes = {cls: float(w.sum() / W) for _, _, w, cls in blocks}
    chains = []
    for ex, ez, w, cls in blocks:
        for i in np.argsort(-w)[:top]:
            chains.append((ex[i], ez[i], float(w[i] / W), cls))
    chains.sort(key=lambda c: -c[2])
    return classes, chains[:top]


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
    # marginals: brute force over all 4^9 Paulis must agree with the coset enumeration
    allp = np.array(list(itertools.product(range(4), repeat=c.n)))      # 0=I 1=X 2=Y 3=Z
    AX, AZ = ((allp == 1) | (allp == 2)).astype(np.uint8), ((allp == 2) | (allp == 3)).astype(np.uint8)
    S = np.concatenate([AX @ c.Hz.T % 2, AZ @ c.Hx.T % 2], 1)            # (Z-syndrome, X-syndrome)
    wt = (allp > 0).sum(1); w = (0.1 / 3) ** wt * 0.9 ** (c.n - wt)
    target = np.concatenate([c.Hz @ e % 2, c.Hx @ e % 2])
    sel = (S == target).all(1)
    bx, bz = (w[sel] @ AX[sel]) / w[sel].sum(), (w[sel] @ AZ[sel]) / w[sel].sum()
    gx, gz = marginals(c, 'DEP', 0.1, cx, cz)
    assert np.allclose(bx, gx) and np.allclose(bz, gz)
    # posterior: class probabilities from brute force agree, and the ML choice is the top class
    cls, chains = posterior(c, 'DEP', 0.1, cx, cz)
    ws = w[sel]; tx = (AX[sel] ^ cx) @ c.ZL % 2; tz = (AZ[sel] ^ cz) @ c.XL % 2
    for (lx, lz), pr in cls.items():
        assert np.isclose(pr, ws[(tx == lx) & (tz == lz)].sum() / ws.sum())
    assert abs(sum(cls.values()) - 1) < 1e-9 and chains[0][2] == max(ch[2] for ch in chains)
    assert np.isclose(chains[0][2], ws.max() / ws.sum())
    print('ml ok')

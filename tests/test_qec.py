"""Run: python -m tests.test_qec   (plain asserts, no framework)"""
import numpy as np
from qiskit_aer import AerSimulator

from qec.code import SurfaceCode
from qec.sim import memory_circuit, measure_puzzles, mwpm_correct, memory_experiment, _bits

rng = np.random.default_rng(1)

# 1. Qiskit-measured syndromes == parity-check prediction, for random X/Y/Z errors, d=3 and 5
for d in (3, 5):
    code = SurfaceCode(d)
    errs = [((rng.random(code.n) < .2).astype(np.uint8), (rng.random(code.n) < .2).astype(np.uint8))
            for _ in range(30)]
    syn = measure_puzzles(code, errs, readings=3)
    for (ex, ez), s in zip(errs, syn):
        for r in s:
            assert (r == code.syndrome(ex, ez)).all(), (d, ex, ez, r)
print('qiskit syndromes match parity checks')

# 2. every single-qubit error is corrected by MWPM; a full logical string is a logical failure
for d in (3, 5):
    code = SurfaceCode(d)
    for q in range(code.n):
        for ex, ez in [(1, 0), (0, 1), (1, 1)]:
            e_x = np.zeros(code.n, np.uint8); e_z = np.zeros(code.n, np.uint8)
            e_x[q], e_z[q] = ex, ez
            cx, cz = mwpm_correct(code, code.syndrome(e_x, e_z))
            assert not code.logical_failure(e_x ^ cx, e_z ^ cz)
    assert code.logical_failure(code.XL.copy(), np.zeros(code.n, np.uint8))
    assert code.logical_failure(np.zeros(code.n, np.uint8), code.ZL.copy())
print('MWPM corrects all weight-1 errors')

# 3. noiseless memory circuit: Z syndromes all zero, X syndromes stable across rounds, ZL = 0
code = SurfaceCode(3)
m = len(code.stabs)
mem = AerSimulator(method='stabilizer').run(memory_circuit(code, 3), shots=50, memory=True).result().get_memory()
for s in mem:
    b = _bits(s)
    rounds = b[:3 * m].reshape(3, m)
    assert not rounds[:, code.z_ids].any()
    assert (rounds[0] == rounds[1]).all() and (rounds[1] == rounds[2]).all()
    assert (b[3 * m:] @ code.ZL) % 2 == 0
print('noiseless memory circuit is stable')

# 4. below threshold, bigger code is better (circuit-level noise, p = 0.3%)
p3 = memory_experiment(3, 0.003, 3000, seed=7)
p5 = memory_experiment(5, 0.003, 3000, seed=7)
print(f'p=0.3%: d=3 -> {p3:.4f}, d=5 -> {p5:.4f}')
assert p5 < p3

# 5. circuit-level DEM: no single fault is an invisible logical error or a hyperedge,
#    and decoding on it beats the uniform graph on the same settings
from qec.dem import build_dem, memory_experiment_dem
for d in (3, 5):
    _, st = build_dem(SurfaceCode(d), d, 0.001)
    assert st['undetectable_logical'] == 0 and st['hyper'] == 0, st
q3 = memory_experiment_dem(3, 0.003, 3000, seed=7)
print(f'p=0.3%, d=3: uniform graph {p3:.4f} -> circuit-level DEM {q3:.4f}')
assert q3 < p3

# 6. GF(2) rank: n - rank(Hx) - rank(Hz) = 1 encoded logical qubit
def rank_gf2(M):
    M = M.copy() % 2; r = 0
    for c in range(M.shape[1]):
        piv = np.flatnonzero(M[r:, c])
        if not len(piv):
            continue
        M[[r, r + piv[0]]] = M[[r + piv[0], r]]
        M[(M[:, c] == 1) & (np.arange(len(M)) != r)] ^= M[r]
        r += 1
        if r == len(M):
            break
    return r
for d in (3, 5, 7):
    c = SurfaceCode(d)
    assert c.n - rank_gf2(c.Hx) - rank_gf2(c.Hz) == 1, d
print('GF(2) ranks: exactly one logical qubit for d = 3, 5, 7')

# 7. code distance = weight of the lightest undetectable logical, computed exactly (min-plus DP)
from qec.dp import min_weight_logical
for d in (3, 5, 7):
    c = SurfaceCode(d)
    dx, dz = min_weight_logical(c.Hz, c.ZL), min_weight_logical(c.Hx, c.XL)
    assert dx == dz == d, (d, dx, dz)
print('code distance: lightest logical X and Z have weight exactly d for d = 3, 5, 7')

# 8. every weight-2 Pauli error is corrected at d=5 (MWPM and our correlated MWPM)
import itertools
from qec.correlated import CorrelatedMWPM
c = SurfaceCode(5); corr = CorrelatedMWPM(c, 0.05); n2 = 0
from qec.sim import mwpm_decoders
decs = mwpm_decoders(c)
for q1, q2 in itertools.combinations(range(c.n), 2):
    for a, b in itertools.product(((1, 0), (0, 1), (1, 1)), repeat=2):
        ex = np.zeros(c.n, np.uint8); ez = np.zeros(c.n, np.uint8)
        ex[q1], ez[q1] = a; ex[q2], ez[q2] = b
        s = c.syndrome(ex, ez)
        for cx, cz in (mwpm_correct(c, s, decs), corr.decode(s)):
            assert not c.logical_failure(ex ^ cx, ez ^ cz), (q1, q2, a, b)
        n2 += 1
print(f'd=5: all {n2} weight-2 Pauli errors corrected by MWPM and by correlated MWPM')

# 9. stabilizer invariance: adding any stabilizer never changes the syndrome or the logical class
from qec.ml import _span
c = SurfaceCode(3)
GX, GZ = _span(c.Hx), _span(c.Hz)
for _ in range(500):
    ex = (rng.random(c.n) < .3).astype(np.uint8); ez = (rng.random(c.n) < .3).astype(np.uint8)
    gx, gz = GX[rng.integers(len(GX))], GZ[rng.integers(len(GZ))]
    assert (c.syndrome(ex ^ gx, ez ^ gz) == c.syndrome(ex, ez)).all()
    assert (ex @ c.ZL) % 2 == ((ex ^ gx) @ c.ZL) % 2 and (ez @ c.XL) % 2 == ((ez ^ gz) @ c.XL) % 2
print('stabilizer invariance: 500 random errors x stabilizers keep syndrome and logical class')

# 10. Qiskit consistency at d=7 too (145-qubit circuits on Aer's stabilizer simulator)
c = SurfaceCode(7)
errs = [((rng.random(c.n) < .1).astype(np.uint8), (rng.random(c.n) < .1).astype(np.uint8)) for _ in range(10)]
for (ex, ez), s in zip(errs, measure_puzzles(c, errs, readings=2)):
    assert (s == c.syndrome(ex, ez)).all()
print('d=7: Qiskit-measured syndromes match parity checks')

# 11. DP: normalisation, and table_dep against brute force over all 4^9 Paulis
from qec.dp import table_x, table_dep, syndrome_bits
for d in (3, 5):
    assert abs(table_x(SurfaceCode(d), 0.07).sum() - 1) < 1e-9
c = SurfaceCode(3); T = table_dep(c, 0.12)
assert abs(T.sum() - 1) < 1e-9
allp = np.array(list(itertools.product(range(4), repeat=9)))
AX, AZ = ((allp == 1) | (allp == 2)).astype(np.uint8), ((allp == 2) | (allp == 3)).astype(np.uint8)
w = (0.12 / 3) ** (allp > 0).sum(1) * 0.88 ** (allp == 0).sum(1)
B = np.zeros_like(T)
idx = syndrome_bits(np.concatenate([AX @ c.Hz.T % 2, AZ @ c.Hx.T % 2], 1))
np.add.at(B, (idx, AX @ c.ZL % 2 + 2 * (AZ @ c.XL % 2)), w)
assert np.allclose(T, B)
print('DP: tables sum to 1; depolarizing table equals brute force over 262,144 Paulis')
print('all tests passed')

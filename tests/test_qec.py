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
# 12. puzzle pool is unbiased given the syndrome: decoder wins match the posterior the game shows
import json
from pathlib import Path
LV = json.loads(Path('game/levels.js').read_text()[len('window.LEVELS = '):-2])['levels']
for L in LV:
    P = [z for z in L['puzzles'] if 'post' in z]
    if not P:
        continue
    for key, prob in (('mwpm_ok', lambda z: next(c[2] for c in z['post']['cls'] if c[:2] == [0, 0])),
                      ('ml_ok', lambda z: z['qstar'])):
        if key not in P[0]:
            continue
        q = np.array([prob(z) for z in P]); k = sum(z[key] for z in P)
        zsc = (k - q.sum()) / np.sqrt((q * (1 - q)).sum())
        assert abs(zsc) < 4, (L['name'], key, k, q.sum())
print('puzzle pools: decoder wins agree with the posterior (|z| < 4) on every level with a posterior')

# 13. trap selection looks at the syndrome only: under one trap syndrome the logical classes keep P(class | s)
import scripts.make_levels as ml_
from qec.ml import posterior
lv3 = next(l for l in ml_.LEVELS if l['id'] == 3)
c = SurfaceCode(3); D = ml_.Decoders(c, lv3)
ml_.PER_LEVEL = 1200
pool, nt = ml_.sample_pool(c, lv3, D, np.random.default_rng(3))
traps = {}
for ex, ez, p in pool:
    s = c.syndrome(ex, ez)
    if ml_.is_trap(c, lv3, D, s):
        traps.setdefault(s.tobytes(), []).append((ex, ez))
assert sum(map(len, traps.values())) == nt == 600
key = max(traps, key=lambda k: len(traps[k]))
s = np.frombuffer(key, np.uint8)
cx, cz = mwpm_correct(c, s)
cls, _ = posterior(c, 'DEP', lv3['p'], cx, cz)
obs = {}
for ex, ez in traps[key]:
    k = (int((ex ^ cx) @ c.ZL % 2), int((ez ^ cz) @ c.XL % 2)); obs[k] = obs.get(k, 0) + 1
n = len(traps[key])
assert len(obs) >= 2, 'a trap syndrome must still let MWPM be right sometimes'
for k, pr in cls.items():
    assert abs(obs.get(k, 0) - n * pr) < 4 * np.sqrt(n * pr * (1 - pr)) + 1, (k, obs, n, cls)
print(f'trap syndrome seen {n} times: logical classes {obs} vs posterior', {k: round(v, 3) for k, v in cls.items()})

# 14. DEM: combination rules, and single faults traced by the Pauli frame == the same fault in Qiskit
from qiskit.circuit import CircuitInstruction
from qiskit.circuit.library import XGate, YGate, ZGate
from qec.dem import combine_faults, fault_table, detectors
e, _ = combine_faults([(0, (1, 2), False, .1), (0, (1, 2), False, .2)]); assert np.isclose(e[((1, 2), False)], .3)
e, _ = combine_faults([(0, (1, 2), False, .1), (1, (1, 2), False, .2)]); assert np.isclose(e[((1, 2), False)], .26)
c, R = SurfaceCode(3), 2
qc = memory_circuit(c, R)
faults, det, obs = fault_table(c, R, 0.01)
gate = {(1, 0): XGate(), (1, 1): YGate(), (0, 1): ZGate()}
pick = [i for i in rng.permutation(len(faults)) if faults[i][1] == 'pauli'][:40]
sim = AerSimulator(method='stabilizer')
for i in pick:
    k, _, payload, _ = faults[i]
    q2 = qc.copy()
    for j, (q, x, z) in enumerate(payload):
        if x or z:
            q2.data.insert(k + 1 + j, CircuitInstruction(gate[(x, z)], [q2.qubits[q]]))
    s = sim.run(q2, shots=1, memory=True).result().get_memory()[0]
    rec = np.array([np.frombuffer(s.replace(' ', '')[::-1].encode(), np.uint8) - 48], bool)
    d2, o2 = detectors(c, R, rec)
    assert (d2[0] == det[i]).all() and o2[0] == obs[i], i
print('DEM: 40 single Pauli faults injected in Qiskit flip exactly the detectors the Pauli frame predicts')

# 15. cosmic rays: background and burst compose as Paulis (XOR), checked against the exact rate
from scripts.cosmic import depolarize, burst_mask
c, N, p = SurfaceCode(3), 60000, 0.5
ex, ez = depolarize(rng.random((N, c.n)) < p)
bx, bz = depolarize(burst_mask(c, N, 1.0, 1) & (rng.random((N, c.n)) < 0.5))
centre = c.data.index((1, 1))
ident = (~(ex ^ bx) & ~(ez ^ bz))[:, centre].mean()
h = 0.5                                                   # centre qubit is inside every 3x3 patch
assert abs(ident - ((1 - p) * (1 - h) + p * h / 3)) < 0.01, ident     # XOR rule; the OR rule gives 0.25
print(f'cosmic: P(identity) on an overlapped qubit {ident:.3f}, Pauli composition predicts {(1 - p) * (1 - h) + p * h / 3:.3f}')
print('all tests passed')

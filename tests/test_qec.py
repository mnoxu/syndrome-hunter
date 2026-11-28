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
print('all tests passed')

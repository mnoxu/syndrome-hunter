"""Correlated bursts ("cosmic rays") and quantum-memory lifetimes -> results/cosmic.json, game/cosmic.js

Run: python -m scripts.cosmic

1. Error floor: iid bit-flips p plus, with probability q per cycle, a burst that flips each qubit in a
   (2r+1)x(2r+1) patch with probability 1/2. Independent noise is suppressed exponentially in d; a burst
   larger than the code can absorb is not, so the logical error rate flattens onto a floor ~ q.
2. Survival mode reference: the per-cycle MWPM logical error rate p_L for the game's Quantum Memory
   settings, and the mean lifetime 1/p_L (cycles until the first logical error, P(survive t) = (1-p_L)^t).
"""
import json
from pathlib import Path
import numpy as np
import pymatching
from qec.code import SurfaceCode

rng = np.random.default_rng(99)


def burst_mask(code, shots, q, r):
    """(shots, n) mask of qubits inside a randomly placed patch, for the shots where a burst happens."""
    d = code.d
    rc = np.array(code.data)
    hit = rng.random(shots) < q
    cr, cc = rng.integers(0, d, shots), rng.integers(0, d, shots)
    inside = (np.abs(rc[None, :, 0] - cr[:, None]) <= r) & (np.abs(rc[None, :, 1] - cc[:, None]) <= r)
    return inside & hit[:, None]


def floor_curve(p, q, r, shots=200_000):
    out = {}
    for d in (3, 5, 7, 9, 11):
        code = SurfaceCode(d)
        m = pymatching.Matching.from_check_matrix(code.Hz)
        ex = rng.random((shots, code.n)) < p
        if q:
            ex ^= burst_mask(code, shots, q, r) & (rng.random((shots, code.n)) < 0.5)
        ex = ex.astype(np.uint8)
        corr = m.decode_batch(ex @ code.Hz.T % 2)
        out[d] = float(((ex ^ corr) @ code.ZL % 2).mean())
    return out


def survival_pl(d, p, q, r, shots=200_000):
    """Per-cycle MWPM failure for depolarizing p plus depolarizing bursts (each patch qubit hit w.p. 1/2)."""
    code = SurfaceCode(d)
    mx = pymatching.Matching.from_check_matrix(code.Hx)
    mz = pymatching.Matching.from_check_matrix(code.Hz)
    hit = rng.random((shots, code.n)) < p
    if q:
        hit |= burst_mask(code, shots, q, r) & (rng.random((shots, code.n)) < 0.5)
    kind = rng.integers(0, 3, (shots, code.n))
    ex = (hit & (kind != 2)).astype(np.uint8); ez = (hit & (kind != 0)).astype(np.uint8)
    cx = mz.decode_batch(ex @ code.Hz.T % 2); cz = mx.decode_batch(ez @ code.Hx.T % 2)
    fail = ((ex ^ cx) @ code.ZL % 2) | ((ez ^ cz) @ code.XL % 2)
    return float(fail.mean())


P, Q = 0.01, 0.01
res = {'p': P, 'q': Q, 'floor': {
    'none': floor_curve(P, 0, 0),
    'r1': floor_curve(P, Q, 1),
    'r2': floor_curve(P, Q, 2),
    'chip': floor_curve(P, Q, 99)}}          # a whole-chip event, like the impacts seen on real devices
for k, v in res['floor'].items():
    print(k, {d: f'{x:.2e}' for d, x in v.items()})

SURV = dict(p=0.03, q=0.03, r=1)
res['survival'] = dict(SURV, decoder={})
for d in (3, 5):
    a, b = survival_pl(d, SURV['p'], 0, 0), survival_pl(d, SURV['p'], SURV['q'], SURV['r'])
    res['survival']['decoder'][d] = dict(pl=a, pl_cosmic=b, life=1 / a, life_cosmic=1 / b)
    print(f'survival d={d}: p_L {a:.4f} -> {b:.4f} with cosmic rays, lifetime {1 / a:.0f} -> {1 / b:.0f} cycles')

Path('results/cosmic.json').write_text(json.dumps(res, indent=1))
Path('game/cosmic.js').write_text('window.COSMIC = ' + json.dumps(res) + ';\n')

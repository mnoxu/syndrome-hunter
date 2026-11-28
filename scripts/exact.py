"""Exact decoder benchmarks with syndrome-space DP (no sampling) -> results/exact.json, game/exact.js

Run: python -m scripts.exact

  dep_d3   depolarizing d=3: MWPM, our correlated MWPM, exact optimum  (all exact, 256 syndromes)
  x_dN     bit-flip d=3,5 (MWPM and optimum exact) and d=7 (optimum exact, 2^25-state table)
  dep_d5   depolarizing d=5: MWPM vs correlated MWPM by Monte Carlo (the exact table would need 2^26 states x 4)
"""
import json, time
from pathlib import Path
import numpy as np
import pymatching
from qec.code import SurfaceCode
from qec.dp import table_x, table_dep, exact_rate, all_syndromes
from qec.correlated import CorrelatedMWPM

PS = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18]
res = {'ps': PS}

# ---- depolarizing, d=3, exact
c = SurfaceCode(3)
mz, mx = c.Hz.shape[0], c.Hx.shape[0]
S = all_syndromes(mz + mx)
full = np.zeros((len(S), len(c.stabs)), np.uint8)       # rebuild SurfaceCode.syndrome order: X-checks, then Z-checks
full[:, c.z_ids] = S[:, :mz]; full[:, c.x_ids] = S[:, mz:]
Mz, Mx = pymatching.Matching.from_check_matrix(c.Hz), pymatching.Matching.from_check_matrix(c.Hx)
cx = Mz.decode_batch(S[:, :mz]); cz = Mx.decode_batch(S[:, mz:])
mwpm_cls = (cx @ c.ZL % 2) + 2 * (cz @ c.XL % 2)
rows = []
for p in PS:
    T = table_dep(c, p)
    dec = CorrelatedMWPM(c, p)
    corr = np.array([dec.decode(s) for s in full])
    corr_cls = (corr[:, 0] @ c.ZL % 2) + 2 * (corr[:, 1] @ c.XL % 2)
    r = [p, exact_rate(T, lambda _: mwpm_cls), exact_rate(T, lambda _: corr_cls), exact_rate(T)]
    rows.append(r)
    print(f'dep d=3 p={p:.2f}  MWPM {r[1]:.5f}  correlated {r[2]:.5f}  optimum {r[3]:.5f}  gap closed {(r[1]-r[2])/(r[1]-r[3]):.0%}')
res['dep_d3'] = rows

# ---- bit-flip, exact
for d in (3, 5, 7):
    c = SurfaceCode(d)
    m = c.Hz.shape[0]
    cls = None
    if d <= 5:
        Sx = all_syndromes(m)
        cls = pymatching.Matching.from_check_matrix(c.Hz).decode_batch(Sx) @ c.ZL % 2
    rows = []
    for p in PS:
        t = time.time()
        T = table_x(c, p, np.float32 if d == 7 else np.float64)
        r = [p, exact_rate(T, lambda _: cls) if cls is not None else None, exact_rate(T)]
        rows.append(r)
        print(f'bit-flip d={d} p={p:.2f}  MWPM {r[1]}  optimum {r[2]:.6f}  ({time.time() - t:.1f}s)', flush=True)
    res[f'x_d{d}'] = rows

# ---- depolarizing, d=5, Monte Carlo (same samples for both decoders)
rng = np.random.default_rng(55)
c = SurfaceCode(5)
Mz, Mx = pymatching.Matching.from_check_matrix(c.Hz), pymatching.Matching.from_check_matrix(c.Hx)
N, rows = 20000, []
for p in PS:
    hit, kind = rng.random((N, c.n)) < p, rng.integers(0, 3, (N, c.n))
    ex = (hit & (kind != 2)).astype(np.uint8); ez = (hit & (kind != 0)).astype(np.uint8)
    sz, sx = ex @ c.Hz.T % 2, ez @ c.Hx.T % 2
    fm = (((ex ^ Mz.decode_batch(sz)) @ c.ZL % 2) | ((ez ^ Mx.decode_batch(sx)) @ c.XL % 2)).mean()
    dec, fc = CorrelatedMWPM(c, p), 0
    full = np.zeros((N, len(c.stabs)), np.uint8); full[:, c.z_ids] = sz; full[:, c.x_ids] = sx
    for i in range(N):
        a, b = dec.decode(full[i])
        fc += c.logical_failure(ex[i] ^ a, ez[i] ^ b)
    rows.append([p, float(fm), fc / N])
    print(f'dep d=5 p={p:.2f}  MWPM {fm:.4f}  correlated {fc / N:.4f}', flush=True)
res['dep_d5'] = rows
res['dep_d5_samples'] = N

Path('results/exact.json').write_text(json.dumps(res, indent=1))
Path('game/exact.js').write_text('window.EXACT = ' + json.dumps(res) + ';\n')

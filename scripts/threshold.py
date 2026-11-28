"""Threshold sweeps -> results/threshold.json and game/threshold.js

Run: python -m scripts.threshold [shots]
  code_capacity          iid bit-flips, perfect checks, MWPM on the check matrix
  circuit_level          Qiskit/Aer memory experiment, MWPM on the circuit-level DEM (qec/dem.py)
  circuit_level_uniform  same circuits, MWPM on a uniform space-time graph (kept for comparison)
"""
import json, sys, time
from pathlib import Path
import numpy as np
from qec.sim import memory_experiment, code_capacity
from qec.dem import memory_experiment_dem

shots = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
out = Path('results'); out.mkdir(exist_ok=True)
rng = np.random.default_rng(2026)
res = {'circuit_level': {}, 'circuit_level_uniform': {}, 'code_capacity': {}, 'shots': shots}


def save():
    (out / 'threshold.json').write_text(json.dumps(res, indent=1))
    Path('game/threshold.js').write_text('window.THRESHOLD = ' + json.dumps(res) + ';\n')


cc_ps = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16]
for d in (3, 5, 7, 9):
    res['code_capacity'][d] = [[p, code_capacity(d, p, 50_000, rng)] for p in cc_ps]
print('code capacity done', flush=True)

cl_ps = [0.002, 0.004, 0.006, 0.008, 0.010, 0.012, 0.015]
for key, fn in (('circuit_level', memory_experiment_dem), ('circuit_level_uniform', memory_experiment)):
    for d in (3, 5, 7):
        res[key][d] = []
        for p in cl_ps:
            t = time.time()
            pl = fn(d, p, shots, seed=int(p * 1e6) + d)
            res[key][d].append([p, pl])
            print(f'{key} d={d} p={p:.3f} pL={pl:.4f} ({time.time() - t:.0f}s)', flush=True)
            save()
print('done')

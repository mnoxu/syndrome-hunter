"""Threshold sweeps -> results/threshold.json (used by notebook + game 'Science' screen).

Run: python -m scripts.threshold [shots]
"""
import json, sys, time
from pathlib import Path
import numpy as np
from qec.sim import memory_experiment, code_capacity

shots = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
out = Path('results'); out.mkdir(exist_ok=True)
rng = np.random.default_rng(2026)
res = {'circuit_level': {}, 'code_capacity': {}, 'shots': shots}

cc_ps = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16]
for d in (3, 5, 7, 9):
    res['code_capacity'][d] = [[p, code_capacity(d, p, 50_000, rng)] for p in cc_ps]
print('code capacity done', flush=True)

cl_ps = [0.002, 0.004, 0.006, 0.008, 0.010, 0.012, 0.015]
for d in (3, 5, 7):
    res['circuit_level'][d] = []
    for p in cl_ps:
        t = time.time()
        pl = memory_experiment(d, p, shots, seed=int(p * 1e6) + d)
        res['circuit_level'][d].append([p, pl])
        print(f'd={d} p={p:.3f} pL={pl:.4f} ({time.time() - t:.0f}s)', flush=True)
        (out / 'threshold.json').write_text(json.dumps(res, indent=1))
        Path('game/threshold.js').write_text('window.THRESHOLD = ' + json.dumps(res) + ';\n')
print('done')

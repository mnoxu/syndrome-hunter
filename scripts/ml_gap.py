"""How much room is there to beat MWPM? MWPM vs exact ML failure rates -> results/ml_gap.json

Run: python -m scripts.ml_gap
"""
import json
from pathlib import Path
import numpy as np
from qec.code import SurfaceCode
from qec.sim import mwpm_correct, mwpm_decoders
from qec.ml import ml_x, ml_dep
from qec.greedy import GreedyDecoder, greedy_correct

rng = np.random.default_rng(42)
N = 20000
PS = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18]


def run(d, noise):
    code, decs = SurfaceCode(d), None
    decs = mwpm_decoders(code)
    gdecs = (GreedyDecoder(code.Hx), GreedyDecoder(code.Hz))
    rows = []
    for p in PS:
        cache, fm, fl, fg = {}, 0, 0, 0
        for _ in range(N):
            if noise == 'X':
                ex, ez = (rng.random(code.n) < p).astype(np.uint8), np.zeros(code.n, np.uint8)
            else:
                hit, kind = rng.random(code.n) < p, rng.integers(0, 3, code.n)
                ex, ez = (hit & (kind != 2)).astype(np.uint8), (hit & (kind != 0)).astype(np.uint8)
            s = code.syndrome(ex, ez)
            key = s.tobytes()
            if key not in cache:   # both decoders depend on the syndrome only
                cx, cz = mwpm_correct(code, s, decs)
                ml = (ml_x(code, cx, p), cz) if noise == 'X' else ml_dep(code, cx, cz, p)
                cache[key] = ((cx, cz), ml, greedy_correct(code, s, gdecs))
            (cx, cz), (mx, mz), (gx, gz) = cache[key]
            fg += code.logical_failure(ex ^ gx, ez ^ gz)
            fm += code.logical_failure(ex ^ cx, ez ^ cz)
            fl += code.logical_failure(ex ^ mx, ez ^ mz)
        rows.append([p, fm / N, fl / N, fg / N])     # [p, MWPM, ML, greedy]
        print(f'd={d} {noise} p={p:.2f}  greedy {fg / N:.4f}  MWPM {fm / N:.4f}  ML {fl / N:.4f}', flush=True)
    return rows


res = {'samples': N, 'dep_d3': run(3, 'DEP'), 'x_d3': run(3, 'X'), 'x_d5': run(5, 'X')}
Path('results').mkdir(exist_ok=True)
Path('results/ml_gap.json').write_text(json.dumps(res, indent=1))
Path('game/ml_gap.js').write_text('window.MLGAP = ' + json.dumps(res) + ';\n')

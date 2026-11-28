"""Generate game/levels.json. Every syndrome shown in the game is measured by a Qiskit circuit on Aer.

Run: python -m scripts.make_levels
"""
import json
from pathlib import Path
import numpy as np
from qec.code import SurfaceCode
from qec.sim import measure_puzzles, mwpm_correct, mwpm_decoders

PER_LEVEL = 120
LEVELS = [
    dict(id=1, name='First Light', d=3, noise='X', p=0.07, readings=1, readout_p=0.0,
         blurb='Bit-flips (X) only. Each lit Z-check is next to an odd number of flipped qubits. Find them.'),
    dict(id=2, name='Phase Shift', d=3, noise='XZ', p=0.07, readings=1, readout_p=0.0,
         blurb='Now phase-flips (Z) too, caught by the X-checks. A qubit hit by both is a Y error.'),
    dict(id=3, name='Bigger Shield', d=5, noise='DEP', p=0.05, readings=1, readout_p=0.0,
         blurb='Distance 5: a logical error now needs 3 wrong qubits in a row, not 2.'),
    dict(id=4, name='Edge of Threshold', d=5, noise='DEP', p=0.10, readings=1, readout_p=0.0,
         blurb='Noise is close to the threshold. Long error chains appear. Is the bigger code still worth it?'),
    dict(id=5, name='Lying Lights', d=3, noise='X', p=0.07, readings=5, readout_p=0.10,
         blurb='The checks themselves are noisy now: each light lies 10% of the time. Re-measure (costs points) and trust the majority.'),
]


def sample_error(code, noise, p, rng):
    n = code.n
    if noise == 'X':
        return (rng.random(n) < p).astype(np.uint8), np.zeros(n, np.uint8)
    if noise == 'XZ':
        return (rng.random(n) < p).astype(np.uint8), (rng.random(n) < p).astype(np.uint8)
    hit = rng.random(n) < p                    # depolarizing: X, Y or Z with p/3 each
    kind = rng.integers(0, 3, n)
    return (hit & (kind != 2)).astype(np.uint8), (hit & (kind != 0)).astype(np.uint8)


def bits(a):
    return ''.join(map(str, a.tolist()))


def main():
    rng = np.random.default_rng(1127)
    out = {'levels': []}
    for lv in LEVELS:
        code = SurfaceCode(lv['d'])
        errs = []
        while len(errs) < PER_LEVEL:   # skip errors with an empty syndrome: nothing to play
            ex, ez = sample_error(code, lv['noise'], lv['p'], rng)
            if code.syndrome(ex, ez).any():
                errs.append((ex, ez))
        shown = code.z_ids if lv['noise'] == 'X' else None   # X-only levels hide the X-checks
        syn = measure_puzzles(code, errs, lv['readings'], lv['readout_p'], shown)
        decs = mwpm_decoders(code)
        puzzles, wins = [], 0
        for (ex, ez), rs in zip(errs, syn):
            majority = (rs.sum(0) * 2 > len(rs)).astype(np.uint8)   # decoder sees every reading
            cx, cz = mwpm_correct(code, majority, decs)
            ok = not code.logical_failure(ex ^ cx, ez ^ cz)
            wins += ok
            puzzles.append(dict(ex=bits(ex), ez=bits(ez), readings=[bits(r) for r in rs],
                                mx=bits(cx), mz=bits(cz), mwpm_ok=ok))
        out['levels'].append(dict(
            **lv, mwpm_rate=wins / PER_LEVEL,
            data=code.data, xl=code.XL.nonzero()[0].tolist(), zl=code.ZL.nonzero()[0].tolist(),
            stabs=[dict(pos=s['pos'], type=s['type'], q=[q for q in s['sched'] if q is not None])
                   for s in code.stabs],
            puzzles=puzzles))
        print(f"level {lv['id']} {lv['name']}: MWPM success {wins / PER_LEVEL:.1%}")
    Path('game').mkdir(exist_ok=True)
    # a .js file (not .json) so index.html also works when opened straight from disk
    Path('game/levels.js').write_text('window.LEVELS = ' + json.dumps(out, separators=(',', ':')) + ';\n')


if __name__ == '__main__':
    main()

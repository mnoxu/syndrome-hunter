"""Generate game/levels.json. Every syndrome shown in the game is measured by a Qiskit circuit on Aer.

Run: python -m scripts.make_levels
"""
import json
from pathlib import Path
import numpy as np
from qec.code import SurfaceCode
from qec.sim import measure_puzzles, mwpm_correct, mwpm_decoders
from qec.ml import ml_x, ml_dep

PER_LEVEL = 120
LEVELS = [
    dict(id=1, name='First Light', d=3, noise='X', p=0.07, readings=1, readout_p=0.0,
         blurb='Bit-flips (X) only. Each lit Z-check is next to an odd number of flipped qubits. Find them.'),
    dict(id=2, name='Phase Shift', d=3, noise='XZ', p=0.07, readings=1, readout_p=0.0,
         blurb='Now phase-flips (Z) too, caught by the X-checks. A qubit hit by both is a Y error.'),
    dict(id=3, name='Y Marks the Spot', d=3, noise='DEP', p=0.12, readings=1, readout_p=0.0, traps=0.5,
         blurb='One Y error lights both kinds of check. The decoder counts it as two errors; you can count it as one. '
               'Half of these puzzles are traps where that difference decides the outcome.'),
    dict(id=4, name='Bigger Shield', d=5, noise='DEP', p=0.05, readings=1, readout_p=0.0,
         blurb='Distance 5: a logical error now needs 3 wrong qubits in a row, not 2.'),
    dict(id=5, name='Edge of Threshold', d=5, noise='DEP', p=0.10, readings=1, readout_p=0.0,
         blurb='Noise is close to the threshold. Long error chains appear. Is the bigger code still worth it?'),
    dict(id=6, name='Lying Lights', d=3, noise='X', p=0.07, readings=5, readout_p=0.10,
         blurb='The checks themselves are noisy now: each light lies 10% of the time. '
               'Measure again (costs points) and trust the majority.'),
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


def ml_correct(code, lv, syn, cx, cz):
    """Exact ML correction where it is cheap (d=3, or X-only); None otherwise."""
    if lv['readings'] > 1:
        return None
    if lv['noise'] == 'X':
        return ml_x(code, cx, lv['p']), cz
    if lv['noise'] == 'DEP' and code.d == 3:
        return ml_dep(code, cx, cz, lv['p'])
    return None


def main():
    rng = np.random.default_rng(1127)
    out = {'levels': []}
    for lv in LEVELS:
        code, decs = SurfaceCode(lv['d']), None
        decs = mwpm_decoders(code)
        errs, traps, want_traps = [], [], int(lv.get('traps', 0) * PER_LEVEL)
        while len(errs) < PER_LEVEL - want_traps or len(traps) < want_traps:
            ex, ez = sample_error(code, lv['noise'], lv['p'], rng)
            s = code.syndrome(ex, ez)
            if not s.any():          # empty syndrome: nothing to play
                continue
            if want_traps:           # trap = MWPM fails but the most likely class succeeds
                cx, cz = mwpm_correct(code, s, decs)
                mx, mz = ml_correct(code, lv, s, cx, cz)
                if code.logical_failure(ex ^ cx, ez ^ cz) and not code.logical_failure(ex ^ mx, ez ^ mz):
                    if len(traps) < want_traps:
                        traps.append((ex, ez))
                    continue
            if len(errs) < PER_LEVEL - want_traps:
                errs.append((ex, ez))
        errs += traps
        order = rng.permutation(len(errs))
        errs = [errs[i] for i in order]
        shown = code.z_ids if lv['noise'] == 'X' else None   # X-only levels hide the X-checks
        syn = measure_puzzles(code, errs, lv['readings'], lv['readout_p'], shown)
        puzzles, wins, ml_wins = [], 0, 0
        for (ex, ez), rs in zip(errs, syn):
            if lv['readout_p'] == 0:     # Qiskit measurement must agree with the parity checks
                assert (rs == code.syndrome(ex, ez)).all()
            majority = (rs.sum(0) * 2 > len(rs)).astype(np.uint8)   # decoder sees every reading
            cx, cz = mwpm_correct(code, majority, decs)
            ok = not code.logical_failure(ex ^ cx, ez ^ cz)
            wins += ok
            pz = dict(ex=bits(ex), ez=bits(ez), readings=[bits(r) for r in rs],
                      mx=bits(cx), mz=bits(cz), mwpm_ok=ok)
            ml = ml_correct(code, lv, majority, cx, cz)
            if ml is not None:
                pz['ml_ok'] = not code.logical_failure(ex ^ ml[0], ez ^ ml[1])
                ml_wins += pz['ml_ok']
            puzzles.append(pz)
        out['levels'].append(dict(
            **lv, mwpm_rate=wins / PER_LEVEL,
            data=code.data, xl=code.XL.nonzero()[0].tolist(), zl=code.ZL.nonzero()[0].tolist(),
            stabs=[dict(pos=s['pos'], type=s['type'], q=[q for q in s['sched'] if q is not None])
                   for s in code.stabs],
            puzzles=puzzles))
        extra = f', ML success {ml_wins / PER_LEVEL:.1%}' if 'ml_ok' in puzzles[0] else ''
        print(f"level {lv['id']} {lv['name']}: MWPM success {wins / PER_LEVEL:.1%}{extra}")
    Path('game').mkdir(exist_ok=True)
    # a .js file (not .json) so index.html also works when opened straight from disk
    Path('game/levels.js').write_text('window.LEVELS = ' + json.dumps(out, separators=(',', ':')) + ';\n')


if __name__ == '__main__':
    main()

"""Generate game/levels.js. Every syndrome shown in the game is measured by a Qiskit circuit on Aer.

Run: python -m scripts.make_levels

Each puzzle carries the verdict of every decoder on it (greedy, MWPM, noise-aware MWPM, exact ML
where it is cheap) and, for the heat-vision hint, the exact posterior error probability per qubit.
"""
import json
from pathlib import Path
import numpy as np
import pymatching
from qec.code import SurfaceCode
from qec.sim import measure_puzzles, mwpm_correct, mwpm_decoders
from qec.ml import ml_x, ml_dep, marginals, posterior
from qec.greedy import GreedyDecoder, greedy_correct
from qec.correlated import CorrelatedMWPM
from qec.matching import explain

PER_LEVEL = 120

# Hot Qubits: a d=5 calibration map, 2% everywhere except a few 20% qubits
HOT_D, HOT_BASE, HOT_P = 5, 0.02, 0.20
HOT_SET = [(1, 2), (2, 2), (3, 2), (1, 4), (3, 0), (0, 1)]
HOT_MAP = [HOT_P if (r, c) in HOT_SET else HOT_BASE for r in range(HOT_D) for c in range(HOT_D)]

LEVELS = [
    dict(id=1, name='First Light', d=3, noise='X', p=0.07, readings=1, readout_p=0.0,
         blurb='Bit-flips (X) only. Each lit Z-check is next to an odd number of flipped qubits. Find them.'),
    dict(id=2, name='Phase Shift', d=3, noise='XZ', p=0.07, readings=1, readout_p=0.0,
         blurb='Now phase-flips (Z) too, caught by the X-checks. A qubit hit by both is a Y error.'),
    dict(id=3, name='Y Marks the Spot', d=3, noise='DEP', p=0.12, readings=1, readout_p=0.0, traps=0.5, trap='ml',
         blurb='One Y error lights both kinds of check. The decoder counts it as two errors; you can count it as one. '
               'Half of these puzzles are traps where that difference decides the outcome.'),
    dict(id=4, name='Bigger Shield', d=5, noise='DEP', p=0.05, readings=1, readout_p=0.0,
         blurb='Distance 5: a logical error now needs 3 wrong qubits in a row, not 2.'),
    dict(id=5, name='Edge of Threshold', d=5, noise='DEP', p=0.10, readings=1, readout_p=0.0,
         blurb='Noise is close to the threshold. Long error chains appear. Is the bigger code still worth it?'),
    dict(id=6, name='Hot Qubits', d=HOT_D, noise='HOT', p=HOT_BASE, pmap=HOT_MAP, readings=1, readout_p=0.0,
         traps=0.5, trap='weighted',
         blurb='Real chips are uneven. The dashed qubits fail 20% of the time, the rest 2%. A longer path through '
               'hot qubits can be more likely than a short one through good qubits. Standard MWPM ignores this; '
               'half of these puzzles punish it.'),
    dict(id=7, name='Lying Lights', d=3, noise='X', p=0.07, readings=5, readout_p=0.10,
         blurb='The checks themselves are noisy now: each light lies 10% of the time. '
               'Measure again (costs points) and trust the majority.'),
    dict(id=8, name='Find Your Threshold', d=3, noise='DEP', p=0.12, sweep=[0.04, 0.08, 0.12, 0.16, 0.20],
         readings=1, readout_p=0.0, round=20,
         blurb='Twenty puzzles, four at each noise level from 4% to 20%. At the end you get your own '
               'logical-error curve next to the decoders on the same puzzles.'),
]


TIE = 1.05      # a class must be 5% more likely than another to count as a real preference


def classify(pz, lit):
    """Puzzle category and a difficulty rating (Elo-like scale).

    eps = 1 - max_b P(b | s) is the error rate of the best possible decoder on this very syndrome."""
    if 'post' in pz:
        pr = sorted((c[2] for c in pz['post']['cls']), reverse=True)
        eps = 1 - pr[0]
        mwpm = next(c[2] for c in pz['post']['cls'] if c[:2] == [0, 0])
        trap = pr[0] > TIE * mwpm                                   # the likeliest class is clearly not MWPM's
        coin = len(pr) > 1 and pr[0] <= TIE * pr[1]                 # two classes equally likely: no decoder can do better
        cat = ('Decoder trap' if trap else 'Coin flip' if coin else 'Warm-up' if lit <= 2 and eps < 0.15 else
               'Easy' if eps < 0.15 else 'Medium' if eps < 0.3 else 'Hard')
        return cat, round(900 + 2000 * eps + 60 * lit + (300 if trap else 0))
    return ('Easy' if lit <= 2 else 'Medium' if lit <= 5 else 'Hard'), 900 + 80 * lit


def flip_probs(lv, p):
    return np.array(lv['pmap']) if lv['noise'] == 'HOT' else p


def sample_error(code, noise, p, rng):
    n = code.n
    if noise in ('X', 'HOT'):
        return (rng.random(n) < p).astype(np.uint8), np.zeros(n, np.uint8)
    if noise == 'XZ':
        return (rng.random(n) < p).astype(np.uint8), (rng.random(n) < p).astype(np.uint8)
    hit = rng.random(n) < p                    # depolarizing: X, Y or Z with p/3 each
    kind = rng.integers(0, 3, n)
    return (hit & (kind != 2)).astype(np.uint8), (hit & (kind != 0)).astype(np.uint8)


def bits(a):
    return ''.join(map(str, a.tolist()))


def ml_correct(code, lv, cx, cz):
    """Exact ML correction where it is cheap (d=3, or X-only up to d=5); None otherwise."""
    if lv['readings'] > 1:
        return None
    if lv['noise'] in ('X', 'HOT'):
        return ml_x(code, cx, flip_probs(lv, lv['p'])), cz
    if lv['noise'] == 'DEP' and code.d == 3:
        return ml_dep(code, cx, cz, lv['p'])
    return None


class Decoders:
    def __init__(self, code, lv):
        self.code = code
        self.mwpm = mwpm_decoders(code)
        self.greedy = (GreedyDecoder(code.Hx), GreedyDecoder(code.Hz))
        self.weighted = None
        self.corr = {}                            # our correlated MWPM, one per noise level (depolarizing only)
        if lv['noise'] == 'HOT':                  # noise-aware MWPM: edge weight log((1-p)/p) per qubit
            pm = np.array(lv['pmap'])
            self.weighted = pymatching.Matching.from_check_matrix(code.Hz, weights=np.log((1 - pm) / pm))

    def correlated(self, p):
        if p not in self.corr:
            self.corr[p] = CorrelatedMWPM(self.code, p)
        return self.corr[p]

    def weighted_correct(self, s):
        return self.weighted.decode(s[self.code.z_ids]).astype(np.uint8), np.zeros(self.code.n, np.uint8)


def is_trap(code, lv, D, ex, ez, s):
    cx, cz = mwpm_correct(code, s, D.mwpm)
    if not code.logical_failure(ex ^ cx, ez ^ cz):
        return False
    if lv['trap'] == 'ml':      # a real trap: the likeliest class is clearly better than MWPM's, and it is the truth
        cls, _ = posterior(code, lv['noise'], flip_probs(lv, lv['p']), cx, cz)
        best = max(cls, key=cls.get)
        truth = (int((ex ^ cx) @ code.ZL % 2), int((ez ^ cz) @ code.XL % 2))
        return best == truth and cls[best] > TIE * cls[(0, 0)]
    bx, bz = D.weighted_correct(s)
    return not code.logical_failure(ex ^ bx, ez ^ bz)


def sample_pool(code, lv, D, rng):
    """Errors with a non-empty syndrome (plus the requested share of decoder traps), as (ex, ez, p)."""
    ps = lv.get('sweep', [lv['p']])
    per_p = PER_LEVEL // len(ps)
    pool = []
    for p in ps:
        lvp = dict(lv, p=p)
        errs, traps, want_traps = [], [], int(lv.get('traps', 0) * per_p)
        while len(errs) < per_p - want_traps or len(traps) < want_traps:
            ex, ez = sample_error(code, lv['noise'], flip_probs(lv, p), rng)
            s = code.syndrome(ex, ez)
            if not s.any():          # empty syndrome: nothing to play
                continue
            if want_traps and is_trap(code, lvp, D, ex, ez, s):
                if len(traps) < want_traps:
                    traps.append((ex, ez))
                continue
            if len(errs) < per_p - want_traps:
                errs.append((ex, ez))
        pool += [(ex, ez, p) for ex, ez in errs + traps]
    return [pool[i] for i in rng.permutation(len(pool))]


def main():
    rng = np.random.default_rng(1127)
    out = {'levels': []}
    for lv in LEVELS:
        code = SurfaceCode(lv['d'])
        D = Decoders(code, lv)
        pool = sample_pool(code, lv, D, rng)
        shown = code.z_ids if lv['noise'] in ('X', 'HOT') else None   # X-only levels hide the X-checks
        syn = measure_puzzles(code, [(ex, ez) for ex, ez, _ in pool], lv['readings'], lv['readout_p'], shown)
        puzzles, tally = [], {}
        for (ex, ez, p), rs in zip(pool, syn):
            if lv['readout_p'] == 0:     # Qiskit measurement must agree with the parity checks
                assert (rs == code.syndrome(ex, ez)).all()
            majority = (rs.sum(0) * 2 > len(rs)).astype(np.uint8)   # decoders see every reading
            lvp = dict(lv, p=p)
            cx, cz = mwpm_correct(code, majority, D.mwpm)
            ok = lambda c: not code.logical_failure(ex ^ c[0], ez ^ c[1])
            pz = dict(ex=bits(ex), ez=bits(ez), readings=[bits(r) for r in rs],
                      mx=bits(cx), mz=bits(cz), p=p,
                      mwpm_ok=ok((cx, cz)), greedy_ok=ok(greedy_correct(code, majority, D.greedy)))
            if D.weighted is not None:
                pz['wmwpm_ok'] = ok(D.weighted_correct(majority))
            if lv['noise'] == 'DEP':
                pz['corr_ok'] = ok(D.correlated(p).decode(majority))
            if lv['readings'] == 1:     # why MWPM chose its fix: the exact pairing of lit checks (our bitmask DP)
                pz['match'] = explain(code, majority, D.greedy)
            ml = ml_correct(code, lvp, cx, cz)
            if ml is not None:
                pz['ml_ok'] = ok(ml)
            if lv['readings'] == 1:      # heat-vision hint: posterior error probability per qubit (%)
                hx, hz = marginals(code, lv['noise'], flip_probs(lv, p), cx, cz)
                pz['heat'] = [np.rint(100 * hx).astype(int).tolist(), np.rint(100 * hz).astype(int).tolist()]
            if lv['readings'] == 1 and (code.d == 3 or lv['noise'] in ('X', 'HOT')):
                cls, chains = posterior(code, lv['noise'], flip_probs(lv, p), cx, cz)
                truth = (int((ex ^ cx) @ code.ZL % 2), int((ez ^ cz) @ code.XL % 2))
                if 'ml_ok' in pz:        # the ML decoder must pick the most probable class
                    assert pz['ml_ok'] == (truth == max(cls, key=cls.get)) or np.isclose(*sorted(cls.values())[-2:])
                pz['post'] = dict(cls=[[lx, lz, round(pr, 4)] for (lx, lz), pr in cls.items()],
                                  top=[[bits(a), bits(b), round(pr, 4), lx, lz] for a, b, pr, (lx, lz) in chains])
                pr = np.array([v for v in cls.values() if v > 0])
                pz['H'] = round(float(-(pr * np.log2(pr)).sum()), 3)          # logical entropy, bits
            pz['cat'], pz['rating'] = classify(pz, int(majority.sum()))
            for k in ('greedy_ok', 'mwpm_ok', 'wmwpm_ok', 'corr_ok', 'ml_ok'):
                if k in pz:
                    tally[k] = tally.get(k, 0) + pz[k]
            puzzles.append(pz)
        n = len(puzzles)
        out['levels'].append(dict(
            **lv, mwpm_rate=tally['mwpm_ok'] / n,
            data=code.data, xl=code.XL.nonzero()[0].tolist(), zl=code.ZL.nonzero()[0].tolist(),
            stabs=[dict(pos=s['pos'], type=s['type'], q=[q for q in s['sched'] if q is not None])
                   for s in code.stabs],
            puzzles=puzzles))
        print(f"level {lv['id']} {lv['name']}: {n} puzzles | " +
              ' '.join(f'{k[:-3]} {v / n:.1%}' for k, v in tally.items()))
    Path('game').mkdir(exist_ok=True)
    # a .js file (not .json) so index.html also works when opened straight from disk
    Path('game/levels.js').write_text('window.LEVELS = ' + json.dumps(out, separators=(',', ':')) + ';\n')


if __name__ == '__main__':
    main()

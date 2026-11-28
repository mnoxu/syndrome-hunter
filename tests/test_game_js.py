"""Run: python -m tests.test_game_js   (needs playwright + Edge or Chromium; skipped otherwise)

The game's Quantum Memory noise (game/index.html, memAddErrors) against scripts/cosmic.py:
same composition rule on fixed vectors, same per-qubit Pauli statistics on random ones.
"""
from pathlib import Path
import numpy as np

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    print('playwright not installed: skipped'); raise SystemExit(0)

from qec.code import SurfaceCode
from scripts.cosmic import depolarize, burst_mask

URL = (Path(__file__).resolve().parent.parent / 'game' / 'index.html').as_uri()
CENTRE = SurfaceCode(3).data.index((1, 1))
# Math.random sequence: background hits only the centre (X), a burst lands on (1, 1) and hits only the centre
# with Pauli `k`: 0 -> X, 0.5 -> Y, 0.9 -> Z  (pauli(): floor(3 u) = 0 X, 1 Y, 2 Z)
VEC = """(k) => {
  startSurvival(3); memStop && memStop();
  const n = st.L.data.length, seq = [];
  for (let q = 0; q < n; q++) seq.push(...(q === %d ? [0, 0] : [0.99]));
  seq.push(0, 0.4, 0.4);
  for (let q = 0; q < n; q++) seq.push(...(q === %d ? [0.1, k] : [0.9]));
  const R = Math.random; let i = 0; Math.random = () => seq[i++];
  st.ex = new Array(n).fill(0); st.ez = new Array(n).fill(0);
  try { memAddErrors(); } finally { Math.random = R; }
  return [st.ex[%d], st.ez[%d], i === seq.length];
}""" % (CENTRE, CENTRE, CENTRE, CENTRE)
STATS = """(N) => {
  startSurvival(3); memStop && memStop();
  const n = st.L.data.length, p0 = SURV.p, q0 = SURV.q; SURV.p = 0.5; SURV.q = 1;
  let ident = 0;
  for (let t = 0; t < N; t++) {
    st.ex = new Array(n).fill(0); st.ez = new Array(n).fill(0); memAddErrors();
    ident += !st.ex[%d] && !st.ez[%d];
  }
  SURV.p = p0; SURV.q = q0;
  return ident / N;
}""" % (CENTRE, CENTRE)

with sync_playwright() as pw:
    try:
        b = pw.chromium.launch(channel='msedge')
    except Exception:
        b = pw.chromium.launch()
    pg = b.new_page(); errs = []
    pg.on('pageerror', lambda e: errs.append(str(e)))
    pg.goto(URL)
    pg.wait_for_function('window.LEVELS && typeof startSurvival === "function"')
    for k, expect in ((0, (0, 0)), (0.5, (0, 1)), (0.9, (1, 1))):          # X then X/Y/Z  ->  I / Z / Y
        x, z, used = pg.evaluate(VEC, k)
        burst = [(1, 0), (1, 1), (0, 1)][int(3 * k)]                    # the same vector, composed in Python
        py_vec = (1 ^ burst[0], 0 ^ burst[1])
        assert used and (x, z) == expect == py_vec, (k, x, z, expect)
    js = pg.evaluate(STATS, 30000)
    names = pg.evaluate('LEVELS.map(l => l.name)')
    b.close()
assert not errs, errs
assert names[7] == 'Your Logical Error Curve'

c, N, p, h = SurfaceCode(3), 60000, 0.5, 0.5
ex, ez = depolarize(np.random.default_rng(4).random((N, c.n)) < p)
bx, bz = depolarize(burst_mask(c, N, 1.0, 1) & (np.random.default_rng(5).random((N, c.n)) < 0.5))
py = (~(ex ^ bx) & ~(ez ^ bz))[:, CENTRE].mean()
exact = (1 - p) * (1 - h) + p * h / 3
assert abs(js - exact) < 0.012 and abs(py - exact) < 0.01, (js, py, exact)
print(f'cosmic: fixed vectors X*X=I, X*Y=Z, X*Z=Y in the game; P(identity) game {js:.3f}, python {py:.3f}, exact {exact:.3f}')
print('game js tests passed')

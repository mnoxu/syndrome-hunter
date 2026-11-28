"""Greedy matching decoder: the baseline between "a human" and MWPM.

Same matching graph as MWPM (checks are nodes, each qubit is an edge, weight-1 columns go to a
boundary node), but instead of a global minimum-weight perfect matching it repeatedly pairs the two
closest defects (or a defect with the boundary) and commits to that choice.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


class GreedyDecoder:
    def __init__(self, H, weights=None):
        H = np.asarray(H)
        self.m, self.n = H.shape
        w = np.ones(self.n) if weights is None else np.asarray(weights, float)
        best = {}                                        # (u, v) -> (weight, qubit); keep the lightest parallel edge
        for q in range(self.n):
            cs = np.flatnonzero(H[:, q])
            u, v = (cs[0], cs[1]) if len(cs) == 2 else (cs[0], self.m)
            key = (min(u, v), max(u, v))
            if key not in best or w[q] < best[key][0]:
                best[key] = (w[q], q)
        rows, cols, vals = [], [], []
        self.edge_q = {}
        for (u, v), (wt, q) in best.items():
            rows += [u, v]; cols += [v, u]; vals += [wt, wt]
            self.edge_q[(u, v)] = self.edge_q[(v, u)] = q
        G = csr_matrix((vals, (rows, cols)), shape=(self.m + 1, self.m + 1))
        self.D, self.P = dijkstra(G, directed=False, return_predecessors=True)

    def _path(self, a, b, corr):
        while b != a:
            p = self.P[a, b]
            corr[self.edge_q[(p, b)]] ^= 1
            b = p

    def decode(self, syndrome):
        defects = list(np.flatnonzero(syndrome))
        corr = np.zeros(self.n, np.uint8)
        while defects:
            best = None
            for i, a in enumerate(defects):
                cands = [(self.D[a, self.m], a, self.m)] + [(self.D[a, b], a, b) for b in defects[i + 1:]]
                c = min(cands)
                if best is None or c < best:
                    best = c
            _, a, b = best
            self._path(a, b, corr)
            defects.remove(a)
            if b != self.m:
                defects.remove(b)
        return corr


def greedy_correct(code, syndrome, decs=None):
    gx, gz = decs or (GreedyDecoder(code.Hx), GreedyDecoder(code.Hz))
    return gz.decode(syndrome[code.z_ids]), gx.decode(syndrome[code.x_ids])   # (cx, cz)


if __name__ == '__main__':
    from qec.code import SurfaceCode
    rng = np.random.default_rng(3)
    for d in (3, 5, 7):
        c = SurfaceCode(d)
        decs = (GreedyDecoder(c.Hx), GreedyDecoder(c.Hz))
        for q in range(c.n):                              # every single error is corrected
            e = np.zeros(c.n, np.uint8); e[q] = 1
            cx, cz = greedy_correct(c, c.syndrome(e, e), decs)
            assert not c.logical_failure(e ^ cx, e ^ cz)
        for _ in range(300):                             # the syndrome is always cleared
            ex = (rng.random(c.n) < .1).astype(np.uint8); ez = (rng.random(c.n) < .1).astype(np.uint8)
            cx, cz = greedy_correct(c, c.syndrome(ex, ez), decs)
            assert not c.syndrome(ex ^ cx, ez ^ cz).any()
    print('greedy ok')

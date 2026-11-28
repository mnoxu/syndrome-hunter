"""Rotated surface code geometry: data qubits, stabilizers, logicals, parity-check matrices.

Layout (d=3), data qubits at (row, col), plaquettes at corners (i, j), 0 <= i, j <= d:
  X plaquettes: (i+j) even, weight-2 ones on the top/bottom boundary
  Z plaquettes: (i+j) odd,  weight-2 ones on the left/right boundary
"""
import numpy as np


class SurfaceCode:
    def __init__(self, d):
        assert d >= 3 and d % 2 == 1
        self.d = d
        self.data = [(r, c) for r in range(d) for c in range(d)]
        self.n = len(self.data)
        idx = {q: i for i, q in enumerate(self.data)}
        # each stabilizer: dict(pos=(i,j), type='X'|'Z', sched=[4 data idx or None in CNOT order])
        self.stabs = []
        for i in range(d + 1):
            for j in range(d + 1):
                is_x = (i + j) % 2 == 0
                bulk = 0 < i < d and 0 < j < d
                top_bottom = i in (0, d) and 0 < j < d and is_x
                left_right = j in (0, d) and 0 < i < d and not is_x
                if not (bulk or top_bottom or left_right):
                    continue
                nw, ne, sw, se = (i - 1, j - 1), (i - 1, j), (i, j - 1), (i, j)
                # standard hook-safe schedule: X stabs "Z-shape", Z stabs "N-shape"
                order = [nw, ne, sw, se] if is_x else [nw, sw, ne, se]
                self.stabs.append(dict(pos=(i, j), type='X' if is_x else 'Z',
                                       sched=[idx.get(q) for q in order]))
        # X stabs first, then Z stabs (fixed ordering used everywhere)
        self.stabs.sort(key=lambda s: (s['type'] != 'X', s['pos']))
        self.x_ids = [k for k, s in enumerate(self.stabs) if s['type'] == 'X']
        self.z_ids = [k for k, s in enumerate(self.stabs) if s['type'] == 'Z']
        H = np.zeros((len(self.stabs), self.n), dtype=np.uint8)
        for k, s in enumerate(self.stabs):
            for q in s['sched']:
                if q is not None:
                    H[k, q] = 1
        self.H = H
        self.Hx = H[self.x_ids]  # detects Z errors
        self.Hz = H[self.z_ids]  # detects X errors
        # logical Z = Z on row 0, logical X = X on column 0
        self.ZL = np.array([1 if r == 0 else 0 for r, c in self.data], dtype=np.uint8)
        self.XL = np.array([1 if c == 0 else 0 for r, c in self.data], dtype=np.uint8)

    def syndrome(self, ex, ez):
        """Full syndrome (X stabs then Z stabs) for X-error bits ex and Z-error bits ez."""
        return np.concatenate([self.Hx @ ez % 2, self.Hz @ ex % 2]).astype(np.uint8)

    def logical_failure(self, ex, ez):
        """Residual error (ex, ez) after correction: True if it is not a stabilizer."""
        if self.syndrome(ex, ez).any():
            return True
        return bool((ex @ self.ZL) % 2 or (ez @ self.XL) % 2)


if __name__ == '__main__':
    for d in (3, 5, 7):
        c = SurfaceCode(d)
        assert len(c.stabs) == d * d - 1 and len(c.x_ids) == len(c.z_ids)
        assert not (c.Hx @ c.Hz.T % 2).any(), 'X and Z stabilizers must commute'
        assert not (c.Hz @ c.XL % 2).any() and not (c.Hx @ c.ZL % 2).any(), 'logicals commute with stabs'
        assert (c.XL @ c.ZL) % 2 == 1, 'XL and ZL anticommute'
        assert np.linalg.matrix_rank(c.H) == d * d - 1
    print('code ok')

"""Correlated MWPM: our two-pass decoder that puts Y-error correlations back into matching.

Plain MWPM matches the X part and the Z part of the error independently, so a Y error costs it twice.
Under depolarizing noise, knowing a qubit has an X component changes the odds of a Z component:
    P(Z part | X part)    = P(Y) / (P(X) + P(Y))           = 1/2
    P(Z part | no X part) = P(Z) / (P(I) + P(Z))           = p / (3 - 2p)
So: decode one part, reweight the other graph with these conditional probabilities (weight log((1-q)/q)),
decode it, then use that answer to reweight and re-decode the first part. Run both orders and keep the
pair with the higher depolarizing likelihood. This is in the spirit of Fowler's correlated matching;
it is a heuristic, so we benchmark it against exact maximum likelihood (qec/dp.py).
"""
import numpy as np
import pymatching


class CorrelatedMWPM:
    def __init__(self, code, p):
        self.code, self.p = code, p
        q_lo = p / (3 - 2 * p)
        self.w_lo, self.w_hi = np.log((1 - q_lo) / q_lo), 1e-9        # 1e-9 ~ log(1) = 0 for q = 1/2
        self.mx0 = pymatching.Matching.from_check_matrix(code.Hx)     # Z parts, from X-check syndrome
        self.mz0 = pymatching.Matching.from_check_matrix(code.Hz)     # X parts, from Z-check syndrome
        self.cache = {}

    def _reweighted(self, H, other):
        w = np.where(other == 1, self.w_hi, self.w_lo)
        return pymatching.Matching.from_check_matrix(H, weights=w)

    def _loglik(self, cx, cz):
        k = int((cx | cz).sum())
        return k * np.log(self.p / 3) + (self.code.n - k) * np.log(1 - self.p)

    def decode(self, syndrome):
        """Full syndrome (X-checks then Z-checks, as SurfaceCode.syndrome) -> (cx, cz)."""
        key = syndrome.tobytes()
        if key in self.cache:
            return self.cache[key]
        c = self.code
        sx, sz = syndrome[c.x_ids], syndrome[c.z_ids]
        # order A: X first
        cx = self.mz0.decode(sz).astype(np.uint8)
        cz = self._reweighted(c.Hx, cx).decode(sx).astype(np.uint8)
        cx = self._reweighted(c.Hz, cz).decode(sz).astype(np.uint8)
        A = (cx, cz)
        # order B: Z first
        cz = self.mx0.decode(sx).astype(np.uint8)
        cx = self._reweighted(c.Hz, cz).decode(sz).astype(np.uint8)
        cz = self._reweighted(c.Hx, cx).decode(sx).astype(np.uint8)
        B = (cx, cz)
        out = A if self._loglik(*A) >= self._loglik(*B) else B
        self.cache[key] = out
        return out


if __name__ == '__main__':
    from qec.code import SurfaceCode
    rng = np.random.default_rng(8)
    for d in (3, 5):
        c = SurfaceCode(d)
        dec = CorrelatedMWPM(c, 0.1)
        for q in range(c.n):                                    # every single X, Y, Z error is corrected
            for a, b in ((1, 0), (0, 1), (1, 1)):
                ex = np.zeros(c.n, np.uint8); ez = np.zeros(c.n, np.uint8); ex[q], ez[q] = a, b
                cx, cz = dec.decode(c.syndrome(ex, ez))
                assert not c.logical_failure(ex ^ cx, ez ^ cz)
        for _ in range(200):                                    # always clears the syndrome
            ex = (rng.random(c.n) < .1).astype(np.uint8); ez = (rng.random(c.n) < .1).astype(np.uint8)
            cx, cz = dec.decode(c.syndrome(ex, ez))
            assert not c.syndrome(ex ^ cx, ez ^ cz).any()
    # the canonical trap: two Y errors on the middle row
    c = SurfaceCode(3); ex = np.zeros(9, np.uint8); ez = np.zeros(9, np.uint8); ex[[3, 5]] = 1; ez[[3, 5]] = 1
    cx, cz = CorrelatedMWPM(c, 0.12).decode(c.syndrome(ex, ez))
    print('two-Y trap solved by correlated MWPM:', not c.logical_failure(ex ^ cx, ez ^ cz))
    print('correlated ok')

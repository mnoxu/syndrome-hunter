"""Circuit-level detector error model (DEM) built straight from our Qiskit memory circuit.

Every single fault the Aer noise model can produce (a Pauli after each H/id/CX, a readout flip after
each measurement) is pushed through the Clifford circuit with a vectorized Pauli-frame simulator.
The detectors it flips and whether it flips logical Z become one weighted edge of the matching graph.
This captures hook errors and measurement errors with their true probabilities, which the uniform
space-time graph in sim.py does not.

Probabilities follow Aer's conventions: depolarizing_error(p, 1) applies each of X, Y, Z with p/4,
depolarizing_error(p, 2) each of the 15 two-qubit Paulis with p/16, ReadoutError flips with p.
"""
import itertools
from collections import defaultdict
import numpy as np
import pymatching
from qiskit_aer import AerSimulator

from .code import SurfaceCode
from .sim import memory_circuit, circuit_noise

PAULI1 = [(1, 0), (1, 1), (0, 1)]                       # X, Y, Z as (x, z)
PAULI2 = [(a, b) for a in [(0, 0)] + PAULI1 for b in [(0, 0)] + PAULI1][1:]


def _ops(qc):
    return [(ins.operation.name, [qc.find_bit(q).index for q in ins.qubits],
             [qc.find_bit(c).index for c in ins.clbits]) for ins in qc.data]


def detectors(code, rounds, rec):
    """Measurement records (shots, clbits) -> Z-check detection events (shots, (rounds+1)*mz) and logical Z."""
    m = len(code.stabs)
    zs = np.array(code.z_ids)
    syn = [rec[:, t * m + zs] for t in range(rounds)]
    data = rec[:, rounds * m:]
    syn.append((data.astype(np.uint8) @ code.Hz.T % 2).astype(bool))
    det = [syn[0]] + [syn[t] ^ syn[t - 1] for t in range(1, rounds + 1)]
    obs = (data.astype(np.uint8) @ code.ZL % 2).astype(bool)
    return np.concatenate(det, axis=1), obs


def combine_faults(faults):
    """[(location, detectors, logical flip, prob)] -> ({(detectors, flip): prob}, stats).

    Outcomes of ONE noise location (e.g. the 15 Paulis of one CX channel) are mutually exclusive, so
    outcomes with the same signature add: q = sum q_outcome. Different locations are independent, so
    the same signature from several locations combines by parity: q = (1 - prod(1 - 2 q_j)) / 2.
    ponytail: outcomes of one location with DIFFERENT signatures stay correlated (e.g. a Y = X and Z
    edge together); a graph keeps them as independent edges. Exact joint modelling needs hyperedges.
    """
    at = defaultdict(float)
    for loc, ds, o, q in faults:
        at[(loc, tuple(ds), bool(o))] += q
    stats = dict(silent=0, undetectable_logical=0, hyper=0, hyper_p=0.0, parallel=0, parallel_dropped_p=0.0)
    edges = {}
    for (loc, ds, o), q in at.items():
        if not ds:
            stats['undetectable_logical' if o else 'silent'] += 1
            continue
        if len(ds) > 2:                                 # a matching graph cannot hold a hyperedge
            stats['hyper'] += 1; stats['hyper_p'] += q
            continue
        e = edges.get((ds, o), 0.0)
        edges[(ds, o)] = e * (1 - q) + q * (1 - e)      # independent locations: parity combination
    for (ds, o), q in edges.items():                    # same detectors, different logical effect
        if o and (ds, False) in edges:
            stats['parallel'] += 1; stats['parallel_dropped_p'] += min(q, edges[(ds, False)])
    return edges, stats


def fault_table(code, rounds, p):
    """Every single Aer fault of the memory circuit -> (faults, detectors (F, nd), logical flips (F,)).
    faults[i] = (op index, 'pauli' [(qubit, x, z), ...] | 'flip' clbit, payload, probability)."""
    qc = memory_circuit(code, rounds)
    ops = _ops(qc)
    faults = []                                         # (op index, kind, payload, prob)
    for k, (name, qs, cs) in enumerate(ops):
        if name in ('h', 'id'):
            faults += [(k, 'pauli', [(qs[0], x, z)], p / 4) for x, z in PAULI1]
        elif name == 'cx':
            faults += [(k, 'pauli', [(qs[0], *a), (qs[1], *b)], p / 16) for a, b in PAULI2]
        elif name == 'measure':
            faults.append((k, 'flip', cs[0], p))
    F, NQ, NC = len(faults), qc.num_qubits, qc.num_clbits
    X = np.zeros((F, NQ), bool); Z = np.zeros((F, NQ), bool); R = np.zeros((F, NC), bool)
    at = defaultdict(list)
    for i, f in enumerate(faults):
        at[f[0]].append(i)
    for k, (name, qs, cs) in enumerate(ops):           # propagate all faults together
        if name == 'h':
            q = qs[0]; X[:, q], Z[:, q] = Z[:, q].copy(), X[:, q].copy()
        elif name == 'cx':
            c, t = qs; X[:, t] ^= X[:, c]; Z[:, c] ^= Z[:, t]
        elif name == 'measure':
            R[:, cs[0]] ^= X[:, qs[0]]
        elif name == 'reset':
            X[:, qs[0]] = False; Z[:, qs[0]] = False
        for i in at.get(k, ()):                         # faults happen right after op k
            _, kind, payload, _ = faults[i]
            if kind == 'flip':
                R[i, payload] ^= True
            else:
                for q, x, z in payload:
                    X[i, q] ^= bool(x); Z[i, q] ^= bool(z)
    det, obs = detectors(code, rounds, R)
    return faults, det, obs


def build_dem(code, rounds, p):
    faults, det, obs = fault_table(code, rounds, p)
    F = len(faults)
    edges, stats = combine_faults([(f[0], tuple(int(x) for x in np.flatnonzero(det[i])), bool(obs[i]), f[3])
                                   for i, f in enumerate(faults)])
    stats['faults'] = F
    matching = pymatching.Matching()
    nd = det.shape[1]
    for (ds, o), q in edges.items():
        w = np.log((1 - q) / q)
        fid = {0} if o else set()
        if len(ds) == 1:
            matching.add_boundary_edge(int(ds[0]), fault_ids=fid, weight=w, error_probability=q, merge_strategy='smallest-weight')
        else:
            matching.add_edge(int(ds[0]), int(ds[1]), fault_ids=fid, weight=w, error_probability=q, merge_strategy='smallest-weight')
    matching.ensure_num_fault_ids(1)
    if matching.num_detectors < nd:                     # make sure every detector exists
        matching.add_boundary_edge(nd - 1, weight=50, merge_strategy='smallest-weight')
    # ponytail: merge_strategy='smallest-weight' keeps only the likelier of two parallel edges with
    # different logical effect; stats['parallel'] counts them and stats['parallel_dropped_p'] their loss.
    return matching, stats


def memory_experiment_dem(d, p, shots, rounds=None, seed=None):
    """Same Qiskit/Aer memory experiment as sim.memory_experiment, decoded with the circuit-level DEM."""
    code = SurfaceCode(d)
    rounds = rounds or d
    qc = memory_circuit(code, rounds)
    sim = AerSimulator(method='stabilizer', noise_model=circuit_noise(p), seed_simulator=seed)
    mem = sim.run(qc, shots=shots, memory=True).result().get_memory()
    rec = np.array([np.frombuffer(s.replace(' ', '')[::-1].encode(), np.uint8) - 48 for s in mem], bool)
    det, obs = detectors(code, rounds, rec)
    matching, _ = build_dem(code, rounds, p)
    pred = matching.decode_batch(det.astype(np.uint8))[:, 0].astype(bool)
    return float((pred ^ obs).mean())


if __name__ == '__main__':
    for d in (3, 5):
        _, st = build_dem(SurfaceCode(d), d, 0.001)
        print(d, st)
        assert st['undetectable_logical'] == 0, 'a single fault must never flip the logical silently'
    # combination rules: same location adds (exclusive outcomes), different locations XOR (independent)
    e, _ = combine_faults([(0, (1, 2), False, .1), (0, (1, 2), False, .2)])
    assert np.isclose(e[((1, 2), False)], .3)
    e, _ = combine_faults([(0, (1, 2), False, .1), (1, (1, 2), False, .2)])
    assert np.isclose(e[((1, 2), False)], .1 * .8 + .2 * .9)
    e, st = combine_faults([(0, (1,), False, .1), (1, (1,), True, .05), (2, (1, 2, 3), False, .01), (3, (), False, .01)])
    assert st['parallel'] == 1 and np.isclose(st['parallel_dropped_p'], .05) and st['hyper'] == 1 and st['silent'] == 1
    print('dem ok')

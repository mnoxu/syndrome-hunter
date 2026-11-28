"""Qiskit circuits for the rotated surface code, simulated with Aer's stabilizer method."""
import numpy as np
import pymatching
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

from .code import SurfaceCode


def _round(qc, code, data, anc, clbits):
    """One syndrome-extraction round: 4 CNOT layers in the hook-safe schedule."""
    for k, s in enumerate(code.stabs):
        if s['type'] == 'X':
            qc.h(anc[k])
    for step in range(4):
        for k, s in enumerate(code.stabs):
            q = s['sched'][step]
            if q is None:
                continue
            if s['type'] == 'X':
                qc.cx(anc[k], data[q])
            else:
                qc.cx(data[q], anc[k])
    for k, s in enumerate(code.stabs):
        if s['type'] == 'X':
            qc.h(anc[k])
    qc.measure(anc, clbits)


def _bits(mem):
    """Aer memory string -> uint8 array indexed by clbit (clbit 0 is rightmost)."""
    return np.frombuffer(mem.replace(' ', '')[::-1].encode(), dtype=np.uint8) - 48


# ---------------------------------------------------------------- puzzles (game levels)

def puzzle_circuit(code, ex, ez):
    """Project into the code space (round A), inject the Pauli error, measure again (round B).

    syndrome = A xor B. Round B uses its own ancillas so readout noise can be put on them only.
    """
    m = len(code.stabs)
    data = QuantumRegister(code.n, 'data')
    a0, a1 = QuantumRegister(m, 'ancA'), QuantumRegister(m, 'ancB')
    cr = ClassicalRegister(2 * m, 'syn')
    qc = QuantumCircuit(data, a0, a1, cr)
    _round(qc, code, data, a0, cr[:m])
    qc.barrier()
    for q in range(code.n):
        if ex[q] and ez[q]:
            qc.y(data[q])
        elif ex[q]:
            qc.x(data[q])
        elif ez[q]:
            qc.z(data[q])
    qc.barrier()
    _round(qc, code, data, a1, cr[m:])
    return qc


def measure_puzzles(code, errors, readings=1, readout_p=0.0, noisy_stabs=None):
    """Run one Qiskit circuit per (ex, ez) error; return syndromes shaped (puzzles, readings, m).

    readout_p applies to round-B ancillas of `noisy_stabs` (default: all stabilizers)."""
    m = len(code.stabs)
    sim = AerSimulator(method='stabilizer')
    if readout_p > 0:
        nm = NoiseModel()
        ro = ReadoutError([[1 - readout_p, readout_p], [readout_p, 1 - readout_p]])
        for k in (range(m) if noisy_stabs is None else noisy_stabs):  # round-B ancillas only
            nm.add_readout_error(ro, [code.n + m + k])
        sim = AerSimulator(method='stabilizer', noise_model=nm)
    circs = [puzzle_circuit(code, ex, ez) for ex, ez in errors]
    res = sim.run(circs, shots=readings, memory=True).result()
    out = np.zeros((len(errors), readings, m), dtype=np.uint8)
    for i in range(len(errors)):
        for r, mem in enumerate(res.get_memory(i)):
            b = _bits(mem)
            out[i, r] = b[:m] ^ b[m:]
    return out


def mwpm_decoders(code):
    """(decode Z errors from X-stab syndrome, decode X errors from Z-stab syndrome)."""
    return pymatching.Matching.from_check_matrix(code.Hx), pymatching.Matching.from_check_matrix(code.Hz)


def mwpm_correct(code, syndrome, decs=None):
    mx, mz = decs or mwpm_decoders(code)
    sx, sz = syndrome[code.x_ids], syndrome[code.z_ids]
    return mz.decode(sz).astype(np.uint8), mx.decode(sx).astype(np.uint8)  # (cx, cz)


# ---------------------------------------------------------------- circuit-level memory experiment

def memory_circuit(code, rounds):
    """Z-basis memory: |0>^n, `rounds` noisy syndrome rounds, then measure all data in Z."""
    m = len(code.stabs)
    data, anc = QuantumRegister(code.n, 'data'), QuantumRegister(m, 'anc')
    cr = ClassicalRegister(rounds * m + code.n, 'c')
    qc = QuantumCircuit(data, anc, cr)
    for t in range(rounds):
        if t:
            qc.reset(anc)
        qc.id(data)  # carries idle/data noise once per round
        _round(qc, code, data, anc, cr[t * m:(t + 1) * m])
    qc.measure(data, cr[rounds * m:])
    return qc


def circuit_noise(p):
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(p, 1), ['h', 'id'])
    nm.add_all_qubit_quantum_error(depolarizing_error(p, 2), ['cx'])
    nm.add_all_qubit_readout_error(ReadoutError([[1 - p, p], [p, 1 - p]]))
    return nm


def memory_experiment(d, p, shots, rounds=None, seed=None):
    """Logical error rate of a d-round Z-memory under circuit-level depolarizing noise p, MWPM decoded."""
    code = SurfaceCode(d)
    rounds = rounds or d
    m, mz = len(code.stabs), len(code.z_ids)
    sim = AerSimulator(method='stabilizer', noise_model=circuit_noise(p), seed_simulator=seed)
    mem = sim.run(memory_circuit(code, rounds), shots=shots, memory=True).result().get_memory()
    matching = pymatching.Matching.from_check_matrix(code.Hz, repetitions=rounds + 1)
    fails = 0
    for s in mem:
        b = _bits(s)
        syn = np.zeros((mz, rounds + 1), dtype=np.uint8)
        for t in range(rounds):
            syn[:, t] = b[t * m:(t + 1) * m][code.z_ids]
        final = b[rounds * m:]
        syn[:, rounds] = code.Hz @ final % 2          # perfect final round from data readout
        syn[:, 1:] ^= syn[:, :-1].copy()               # detection events
        corr = matching.decode(syn)
        fails += int((final @ code.ZL + corr @ code.ZL) % 2)
    return fails / shots


def code_capacity(d, p, shots, rng):
    """Logical X failure rate for iid X errors with perfect syndromes (fast numpy sampling, MWPM)."""
    code = SurfaceCode(d)
    m = pymatching.Matching.from_check_matrix(code.Hz)
    ex = (rng.random((shots, code.n)) < p).astype(np.uint8)
    corr = m.decode_batch(ex @ code.Hz.T % 2)
    return float(((ex ^ corr) @ code.ZL % 2).mean())

"""What does a real heavy-hex device do to our syndrome circuit? -> results/device.json, game/device.js

Run: python -m scripts.device_study

Takes the d=3 surface code memory circuit (2 rounds, 17 qubits), transpiles it for IBM's 156-qubit
Heron r2 layout (FakeFez, heavy-hex coupling, CZ native) and simulates it with a Pauli noise model
built from that backend's calibration data (per-gate CZ/SX/X error rates, per-qubit readout error).
Compared against the same logical circuit on an all-to-all device with the median error rates, this
isolates the cost of routing a degree-4 code onto a degree-3 lattice.

ponytail: Pauli (depolarizing) approximation of the calibration; no T1/T2 idling noise, so the device
numbers are optimistic. Idle noise via thermal_relaxation would need a non-stabilizer simulator.
"""
import json
from pathlib import Path
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
from qiskit_ibm_runtime.fake_provider import FakeFez

from qec.code import SurfaceCode
from qec.sim import memory_circuit

SHOTS, ROUNDS = 20000, 2
code = SurfaceCode(3)
m = len(code.stabs)
backend = FakeFez()
T = backend.target


def cliffordize(qc):
    """Rewrite rz(k*pi/2) as z/s/sdg so Aer's stabilizer method can run the transpiled circuit."""
    out = QuantumCircuit(*qc.qregs, *qc.cregs)
    for ins in qc.data:
        op = ins.operation
        if op.name == 'rz':
            th = float(op.params[0])
            k = int(round(th / (np.pi / 2)))
            assert abs(th - k * np.pi / 2) < 1e-6, f'non-Clifford rz({th})'
            k %= 4
            for g in ([], ['s'], ['z'], ['sdg'])[k]:
                getattr(out, g)(ins.qubits[0])
        else:
            out.append(op, ins.qubits, ins.clbits)
    return out


def device_noise(qubits_used):
    nm = NoiseModel()
    for (name, nq) in (('sx', 1), ('x', 1), ('cz', 2)):
        for qargs, props in T[name].items():
            if props is None or props.error is None or not set(qargs) <= qubits_used:
                continue
            lam = props.error * (2 if nq == 1 else 4 / 3)        # avg gate infidelity -> depolarizing param
            nm.add_quantum_error(depolarizing_error(min(lam, 1.0), nq), name, list(qargs))
    for (q,), props in T['measure'].items():
        if q in qubits_used and props.error:
            e = props.error
            nm.add_readout_error(ReadoutError([[1 - e, e], [e, 1 - e]]), [q])
    return nm


def detection_rate(qc, noise):
    mem = AerSimulator(method='stabilizer', noise_model=noise, seed_simulator=11).run(
        qc, shots=SHOTS, memory=True).result().get_memory()
    b = np.array([np.frombuffer(s.replace(' ', '')[::-1].encode(), np.uint8) - 48 for s in mem])
    r1, r2 = b[:, :m], b[:, m:2 * m]
    det = np.concatenate([r1[:, code.z_ids], r1 ^ r2], 1)   # every one of these is 0 without noise
    return float(det.mean())


logical = memory_circuit(code, ROUNDS)
dev = transpile(logical, backend, optimization_level=1, seed_transpiler=7)   # level 3 resynthesizes 2q blocks into non-Clifford angles
dev_c = cliffordize(dev)
used = {dev.find_bit(q).index for ins in dev.data for q in ins.qubits if ins.operation.name != 'barrier'}
ops_l, ops_d = logical.count_ops(), dev.count_ops()

cz_err = [p.error for q, p in T['cz'].items() if p and p.error is not None and set(q) <= used]
sx_err = [p.error for q, p in T['sx'].items() if p and p.error is not None and set(q) <= used]
ro_err = [p.error for q, p in T['measure'].items() if p and p.error and q[0] in used]
med2, med1, medr = float(np.median(cz_err)), float(np.median(sx_err)), float(np.median(ro_err))

# same logical circuit, all-to-all connectivity, median device error rates
flat = NoiseModel()
flat.add_all_qubit_quantum_error(depolarizing_error(med2 * 4 / 3, 2), ['cx'])
flat.add_all_qubit_quantum_error(depolarizing_error(med1 * 2, 1), ['h'])
flat.add_all_qubit_readout_error(ReadoutError([[1 - medr, medr], [medr, 1 - medr]]))

res = dict(
    backend=backend.name, qubits_device=backend.num_qubits, qubits_used=len(used), rounds=ROUNDS, shots=SHOTS,
    logical=dict(two_qubit=int(ops_l.get('cx', 0)), depth=logical.depth()),
    device=dict(two_qubit=int(ops_d.get('cz', 0)), depth=dev.depth(), swaps_equiv=round((ops_d.get('cz', 0) - ops_l.get('cx', 0)) / 3)),
    median_error=dict(cz=med2, sx=med1, readout=medr),
    detection_rate=dict(all_to_all=detection_rate(logical, flat),
                        heavy_hex=detection_rate(dev_c, device_noise(used))),
)
print(json.dumps(res, indent=1))
Path('results/device.json').write_text(json.dumps(res, indent=1))
Path('game/device.js').write_text('window.DEVICE = ' + json.dumps(res) + ';\n')

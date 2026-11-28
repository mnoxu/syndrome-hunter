# Syndrome Hunter

**Play the decoder of a quantum error-correcting code, and find out when you can beat the machine.**

Qiskit Fall Fest 2026 Hackathon, *Beyond* track (McGill prompt: gamifying error detection, mitigation and correction, error-correction sub-track).

![A decoder trap: two Y errors, and MWPM's three-flip answer that completes a logical error](docs/img/trap.png)

Noise flips qubits you can't see. The parity checks of a rotated surface code light up around the damage. You click qubits to flip them back. If the noise and your flips form a chain from edge to edge, every check goes dark but the logical qubit is lost. Each puzzle is also solved by minimum-weight perfect matching (MWPM), the standard decoder, so you always know whether you beat it.

## Run it

```bash
pip install -r requirements.txt
python -m tests.test_qec            # Qiskit syndromes == parity checks, MWPM sanity, threshold sanity
cd game && python -m http.server    # then open http://localhost:8000 (or just open game/index.html)
```

To regenerate the data (all outputs are committed):

```bash
python -m scripts.make_levels       # game/levels.js     ~5 s  (every puzzle measured with Qiskit on Aer)
python -m scripts.threshold 4000    # results/threshold.json + game/threshold.js  ~5 min
python -m scripts.ml_gap            # results/ml_gap.json + game/ml_gap.js        ~1.5 min
```

The walkthrough for the presentation is [`notebooks/syndrome_hunter.ipynb`](notebooks/syndrome_hunter.ipynb), saved with its outputs.

## How Qiskit is used

| Piece | Where |
|---|---|
| Rotated surface code syndrome extraction: per-check ancillas, hook-safe 4-layer CNOT schedule | `qec/sim.py` `_round` |
| **Game puzzles:** project into the code space → inject the Pauli error → measure again on fresh ancillas. Run on `AerSimulator(method='stabilizer')` | `puzzle_circuit`, `measure_puzzles` |
| Noisy checks (level 6): Aer `NoiseModel` readout errors on the measuring ancillas only | `measure_puzzles(readout_p=…)` |
| Circuit-level memory experiment: depolarizing noise on H, CNOT and idle steps, readout errors, *d* rounds, space-time MWPM | `memory_circuit`, `memory_experiment` |

## Levels

| # | Level | Code | Noise | What it teaches |
|---|---|---|---|---|
| 1 | First Light | d=3 | bit-flips | syndromes, matching lit checks |
| 2 | Phase Shift | d=3 | X and Z | X-checks vs Z-checks, Y = both |
| 3 | Y Marks the Spot | d=3 | depolarizing | **decoder traps**: half the puzzles are ones MWPM loses and the most likely explanation wins |
| 4 | Bigger Shield | d=5 | depolarizing 5% | why distance helps |
| 5 | Edge of Threshold | d=5 | depolarizing 10% | long chains near threshold |
| 6 | Lying Lights | d=3 | bit-flips + 10% readout errors | repeated measurement, majority vote, speed vs certainty |

![Lying Lights: five noisy readings per check, the tile shows the majority](docs/img/lying-lights.png)

Scoring: 100 per save, a speed bonus of up to 50, −20 per extra measurement.

## Results

**Threshold** (MWPM, PyMatching):

| Setting | Threshold we measure | Reference |
|---|---|---|
| Perfect checks, iid bit-flips, d = 3…9 | ≈ 9.5% | ≈ 10.3% for MWPM |
| Full circuit noise on Qiskit Aer, d = 3, 5, 7, d rounds | ≈ 0.5–0.75% | ≈ 1% with a full circuit-level matching graph |

At p = 0.2% circuit noise the logical error drops from 1.5% (d=3) to 0.25% (d=5) to 0.08% (d=7).

**Main finding: when a human can beat MWPM.** We compared MWPM against an exact maximum-likelihood (ML) decoder (`qec/ml.py`, brute-force sum over the stabilizer group):

* **Bit-flip noise:** MWPM is effectively optimal. At d=3 it agreed with ML on every syndrome, and at d=5 they were within 1.5%. A player can at best tie.
* **Depolarizing noise:** ML makes **7–17% fewer logical errors** at d=3. The gap comes from **Y errors**. MWPM matches the X and Z parts independently, so one Y costs it two. A player who reads a paired amber and blue light as a single Y error has information the decoder discards. Level 3 is built from exactly these cases.

## Repository

```
qec/code.py        surface code geometry, parity checks, logicals (self-test: python -m qec.code)
qec/sim.py         Qiskit circuits, Aer runs, MWPM decoding, memory experiment
qec/ml.py          exact ML decoder for small codes (self-test: python -m qec.ml)
scripts/           level generator, threshold sweep, MWPM-vs-ML analysis
tests/test_qec.py  end-to-end checks
game/index.html    the game: a single page, no build step, data in levels.js / threshold.js / ml_gap.js
notebooks/         presentation notebook
results/           raw sweep data
```

## Limitations and next steps

* The circuit-level matching graph uses uniform weights and no diagonal hook edges, so its threshold sits below the state of the art. Next step: build a detector error model from the Qiskit circuit and match on that.
* Exact ML does not scale past d=5. Tensor-network contraction (the third decoder in the prompt) is the upgrade path, and would let level 4 and 5 puzzles carry ML labels too.
* Human-vs-decoder statistics are currently kept per browser (localStorage). A shared leaderboard would turn the game into a data source for comparing human and machine decoders.

## License

MIT. Built with [Qiskit](https://www.ibm.com/quantum/qiskit), [Qiskit Aer](https://github.com/Qiskit/qiskit-aer) and [PyMatching](https://github.com/oscarhiggott/PyMatching).

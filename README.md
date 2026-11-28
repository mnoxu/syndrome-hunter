# Syndrome Hunter

**Play. Decode. Discover the physics of fault tolerance.**

**▶ Play in your browser: https://mnoxu.github.io/syndrome-hunter/game/** (no install)

Qiskit Fall Fest 2026 Hackathon, *Beyond* track (McGill prompt: gamifying error detection, mitigation and correction, error-correction sub-track).

Syndrome Hunter is a game on the surface, and an interactive quantum error correction laboratory underneath:

* **Campaign:** levels that build the surface code idea by idea: syndromes, X vs Z checks, Y errors, code distance, threshold, noisy measurements.
* **Decoder Arena:** every puzzle is also solved by **greedy matching** (ours), **MWPM** (PyMatching), **noise-aware MWPM**, **correlated MWPM** (ours) and the **exact maximum-likelihood** decoder, so the player sees after each round who saved the qubit and why. MWPM's pairing is drawn on the board by our own exact matching algorithm.
* **Threshold Lab:** threshold curves from Qiskit circuits up to d=9, and a level that draws the **player's own** logical-error curve against the decoders on the same puzzles.
* **Hardware Lab:** uneven noise (Hot Qubits) and the same circuit transpiled for a real IBM heavy-hex chip with its calibration noise.
* **Quantum Memory:** a survival mode where errors keep arriving every cycle, cosmic rays hit whole patches, and a timer turns decoding into a real-time problem.

Each mechanic is the playable form of a current research question:

| Mechanic | Research question it stands for |
|---|---|
| *What really happened?* panel, decision quality, regret | Degeneracy: many error chains give the same syndrome; the right object is the logical-class posterior |
| Near-tie puzzles | The information limit of a syndrome: the best possible decoder is right only max P(class given lights) of the time, shown after each such puzzle |
| Correlated MWPM in the arena | Correlated decoding: recovering what independent X/Z matching throws away |
| Y Marks the Spot, decoder ladder | When does MWPM fall short of maximum likelihood, and why (correlated X/Z errors) |
| Hot Qubits | Noise-aware decoding with calibration data |
| Quantum Memory timer and backlog rule | Real-time decoding: a decoder slower than the syndrome rate falls behind for good |
| Cosmic rays | Correlated bursts create an error floor that code distance cannot remove |
| Lying Lights | Measurement errors and repeated syndrome extraction |

![A decoder trap: two Y errors, and MWPM's three-flip answer that completes a logical error](docs/img/trap.png)

Noise flips qubits you can't see. The parity checks of a rotated surface code light up around the damage. You click qubits to flip them back. If the noise and your flips form a chain from edge to edge, every check goes dark but the logical qubit is lost. Each puzzle is also solved by minimum-weight perfect matching (MWPM), the standard decoder, so you always know whether you beat it.

## Run it

```bash
pip install -r requirements.txt
python -m tests.test_qec            # Qiskit syndromes == parity checks, MWPM sanity, threshold + DEM sanity
python -m qec.ml && python -m qec.dp && python -m qec.greedy && python -m qec.matching && python -m qec.correlated && python -m qec.dem   # self-tests
cd game && python -m http.server    # then open http://localhost:8000 (or just open game/index.html)
```

To regenerate the data (all outputs are committed):

```bash
python -m scripts.make_levels       # game/levels.js     ~10 s (every puzzle measured with Qiskit on Aer, all decoders run)
python -m scripts.threshold 6000    # results/threshold.json + game/threshold.js  ~25 min
python -m scripts.ml_gap            # results/ml_gap.json + game/ml_gap.js        ~1.5 min
python -m scripts.device_study      # results/device.json + game/device.js        ~40 s
python -m scripts.cosmic            # results/cosmic.json + game/cosmic.js        ~15 s
python -m scripts.exact             # results/exact.json + game/exact.js          ~3 min (exact DP benchmarks)
```

The walkthrough for the presentation is [`notebooks/syndrome_hunter.ipynb`](notebooks/syndrome_hunter.ipynb), saved with its outputs.

## How Qiskit is used

| Piece | Where |
|---|---|
| Rotated surface code syndrome extraction: per-check ancillas, hook-safe 4-layer CNOT schedule | `qec/sim.py` `_round` |
| **Game puzzles:** project into the code space → inject the Pauli error → measure again on fresh ancillas. Run on `AerSimulator(method='stabilizer')` | `puzzle_circuit`, `measure_puzzles` |
| Noisy checks (level 7): Aer `NoiseModel` readout errors on the measuring ancillas only | `measure_puzzles(readout_p=…)` |
| Circuit-level memory experiment: depolarizing noise on H, CNOT and idle steps, readout errors, *d* rounds | `memory_circuit`, `memory_experiment` |
| **Circuit-level detector error model traced through the Qiskit circuit**: every Aer fault pushed through the circuit with a vectorized Pauli-frame simulator, giving the matching graph with hook edges and true weights | `qec/dem.py` |
| **Real-device study:** transpile to IBM heavy-hex (`FakeFez`, 156 qubits), Pauli noise from its calibration data | `scripts/device_study.py` |

## Levels

| # | Level | Code | Noise | What it teaches |
|---|---|---|---|---|
| 1 | First Light | d=3 | bit-flips | syndromes, matching lit checks |
| 2 | Phase Shift | d=3 | X and Z | X-checks vs Z-checks, Y = both |
| 3 | Y Marks the Spot | d=3 | depolarizing | **decoder traps**: about half the puzzles are syndromes where the likeliest logical outcome differs from MWPM's (chosen from the syndrome only, so the hidden error still follows the noise model) |
| 4 | Bigger Shield | d=5 | depolarizing 5% | why distance helps |
| 5 | Edge of Threshold | d=5 | depolarizing 10% | long chains near threshold |
| 6 | Hot Qubits | d=5 | bit-flips, 2% or 20% per qubit (calibration map) | **noise-aware decoding**: about half the puzzles are syndromes where uniform MWPM and MWPM weighted by log((1−p)/p) pick different logical outcomes |
| 7 | Lying Lights | d=3 | bit-flips + 10% readout errors | repeated measurement, majority vote, speed vs certainty |
| 8 | Your Logical Error Curve | d=3 | depolarizing 4→20% | 20 puzzles at rising noise; draws **your own logical-error curve** next to the decoders on the same puzzles (one distance, so a response curve, not a threshold) |

**How puzzles are sampled.** Errors are drawn from each level's noise model and accepted or rejected on the syndrome only: non-empty, and on levels 3 and 6 whether the decoders disagree on that syndrome. A syndrome-only filter leaves P(error | syndrome) unchanged, so the posterior the game shows is the real chance on the puzzles you meet; the test suite checks that decoder wins in every pool match it (|z| < 4). In Lying Lights the non-empty filter is on the true syndrome while you see noisy readings, so it shifts that level's prior; no posterior is shown there. Benchmarks (threshold, ML gap, exact tables, cosmic rays) use unfiltered samples, including empty syndromes and silent logical failures.

![Hot Qubits: uniform MWPM takes the short path through good qubits and loses; noise-aware MWPM saves it](docs/img/hot-qubits.png)

**What really happened?** After each puzzle on levels 1, 2, 3, 6 and 8, the game lists the three likeliest error chains that produce exactly the lights you saw, with their posterior probabilities, and whether your fix survives each one. It also gives your **decision quality**: the probability, given only the lights, that your fix was right, next to MWPM's and the best possible, and your **Bayesian regret** (best minus yours). Each puzzle shows its category and its **logical entropy** H = −Σ P log₂ P after you play, also as a fraction of its maximum log₂ K (K = 2 logical outcomes under bit-flip noise, 4 otherwise), and MWPM's pairing is drawn on the board. Puzzles are picked to match your rating, which moves with normalized decision quality (yours divided by the best possible) where the exact posterior exists, and with the physical outcome elsewhere (levels 4, 5 and 7). Decision quality takes luck out of the human-vs-decoder comparison. You can also state your confidence before applying, and the game shows how well calibrated you are. All of this comes from `qec.ml.posterior`, which enumerates every consistent error and is checked against brute force over all 4⁹ Paulis.

<img src="docs/img/ambiguity.png" alt="After a decoder trap: decision quality 18% for MWPM vs 68% best, and the three likeliest error chains" width="340">

**Quantum Memory** (survival mode, d=3 or d=5, your choice of qubit budget): 3% depolarizing noise arrives every cycle and stays until you correct it. A cosmic ray hits a 3×3 patch in 3% of cycles. Each cycle has a 20 s (d=3) or 30 s (d=5) timer. Miss three in a row and the backlog wins. Your lifetime is compared with MWPM's: on average **36 cycles at d=3 and 114 at d=5** (75 and 267 without cosmic rays), from P(t) = (1 − p_L)^t, the chance of no logical error in t cycles if MWPM corrects every cycle independently (a first-failure probability, not the final state's fidelity). Background noise and bursts are separate Pauli events composed by XOR (X then X is I, X then Z is Y), the same rule in the game and in `scripts/cosmic.py`.

**Decoder Arena:** after every puzzle a table shows whether you, greedy, MWPM, noise-aware MWPM (Hot Qubits) and the best possible decoder (where exact ML is cheap) saved the qubit, and the panel keeps a running count for each.

**Heat vision** (hint, −30): shows, for the selected tool, each qubit's posterior probability of an X-or-Y error (X tool) or a Z-or-Y error (Z tool), given the lights. It is exact on levels 1, 2, 3, 6 and 8, computed by summing over every error consistent with the syndrome (`qec.ml.marginals`, checked against brute force over all 4⁹ Paulis). On levels 4 and 5 (depolarizing, d=5) it is an approximation that treats the X and Z parts as independent with probability 2p/3 each, ignoring Y correlations, and the game labels it approximate. On a decoder trap it lights up the Y errors MWPM misses.

![Lying Lights: five noisy readings per check, the tile shows the majority](docs/img/lying-lights.png)

Scoring: 100 per save, a speed bonus of up to 50, −20 per extra measurement, −30 for heat vision.

## Results

**Threshold** (MWPM, PyMatching):

| Setting | Finite-size crossing (d=3 vs largest d) | Reference threshold |
|---|---|---|
| Perfect checks, iid bit-flips, d = 3…9, logical X failure | ≈ 9.5% | ≈ 10.3% for MWPM |
| Full circuit noise on Qiskit Aer, d = 3, 5, 7, d rounds, circuit-level DEM decoder | ≈ 0.8% (Aer depolarizing parameter) | ≈ 0.7–1% for MWPM |

Below threshold the code does its job. At p = 0.2%, logical errors fall from 0.17% (d=3) to 0.05% (d=5) to 0 in 6,000 shots (d=7).

**Decoder upgrade.** Our first decoder matched on a uniform space-time graph. Replacing it with the detector error model traced through the Qiskit circuit (`qec/dem.py`) cut logical errors **3–9× below threshold** on the same circuits (d=3 at p = 0.2%: 1.47% → 0.17%). The trace also verifies the CNOT schedule: no single fault flips the logical silently, and no fault flips more than two detectors. Fault probabilities are combined correctly: outcomes of one noise location (the 15 Paulis of one CNOT) are mutually exclusive and add, independent locations combine by parity, (1 − Π(1 − 2q))/2. A matching graph still treats the X and Z parts of one Y fault as independent edges; `build_dem` reports hyperedges, silent faults and parallel edges with different logical effect (none at d = 3, 5). The circuit-level numbers were rerun after this fix with the same Aer samples.

The two threshold rows measure different things: the first is code capacity (bit-flips on data only, logical X), the second a circuit-level Z-memory experiment, where p is Aer's depolarizing parameter (a non-identity Pauli with probability 3p/4 after a one-qubit gate, 15p/16 after a CNOT, readout flip p). The game's own DEP model instead uses p as the total non-identity probability (p/3 each).

**Main finding: when a human can beat MWPM.** We compared MWPM against an exact maximum-likelihood (ML) decoder (`qec/ml.py`, brute-force sum over the stabilizer group):

* **Bit-flip noise:** MWPM is effectively optimal. At d=3 it agreed with ML on every syndrome, and at d=5 they were within 1.5%. A player can at best tie.
* **Depolarizing noise:** ML makes **7–15% fewer logical errors** at d=3 (exact). The gap comes from **Y errors**. MWPM matches the X and Z parts independently, so one Y costs it two. A player who reads a paired amber and blue light as a single Y error has information the decoder discards. Level 3 is built from exactly these cases.

## Our algorithms

| Algorithm | What it does | Verified against |
|---|---|---|
| **Syndrome-space DP** (`qec/dp.py`) | Pushes probability through a table indexed by (syndrome, logical class), one qubit at a time: O(n·2^(m+k)) instead of O(2ⁿ) or O(4ⁿ). Gives the exact optimum, and the exact logical error rate of any decoder, with no sampling | Brute force over all 2⁹ patterns; coset enumeration for depolarizing noise |
| **Correlated MWPM** (`qec/correlated.py`) | Decodes one Pauli type, uses P(Z part given X part) = 1/2 vs p/(3−2p) to re-weight the other graph, decodes again, both orders, keeps the likelier pair | All weight-1 errors; syndrome always cleared; exact benchmark |
| **Exact matching by bitmask DP** (`qec/matching.py`) | Dijkstra distances plus a DP over subsets of lit checks. Explains MWPM's pairing in the game | Same optimal weight as PyMatching on 1,200 syndromes (d=3, 5, 7) |
| **Greedy matching** (`qec/greedy.py`) | Baseline: repeatedly pair the closest lit checks | Weight-1 errors, syndrome cleared |
| **Posterior and marginals** (`qec/ml.py`) | Logical-class probabilities, likeliest chains, per-qubit error probabilities | Brute force over all 4⁹ Paulis |
| **Circuit-level DEM** (`qec/dem.py`) | Traces every Aer fault through the Qiskit circuit; same-location outcomes add, independent locations combine by parity | No silent logical faults, no hyperedges, no parallel edges; 40 single faults injected in Qiskit flip the predicted detectors |
| **Puzzle classifier and adaptive pick** (`scripts/make_levels.py`, game) | Category (warm-up, easy, medium, hard, near tie, decoder trap) and difficulty from the best decoder's error rate on that syndrome, using unrounded posteriors; near tie = the two likeliest classes within 5%; Elo-style rating on normalized decision quality | Near ties are never labelled traps; pools are calibrated against the posterior |

**Exact results (no sampling).** Scope: exact for the game's noise model, i.e. perfect syndrome measurements and independent Pauli errors on data qubits. CNOT faults, hook errors and measurement errors are not in these tables; they are covered by the sampled circuit-level experiments (DEM decoder, threshold sweep, device study).

| Setting | MWPM | Correlated MWPM (ours) | Optimum |
|---|---|---|---|
| d=3 bit-flip | **exactly optimal** at every p | — | same |
| d=5 bit-flip | at most 1.2% above optimum | — | exact |
| d=7 bit-flip | — | — | exact (2²⁵-state table) |
| d=3 depolarizing | 7–15% above optimum | **closes 55–59% of the gap** | exact |
| d=5 depolarizing (20,000 samples) | baseline | **19–33% fewer logical errors** below 10% noise | — |

**The decoder ladder** (d=5, bit-flip noise, 20,000 samples per point): greedy matching fails **8× as often as MWPM** at p = 2% (1.47% vs 0.19%), and MWPM sits within sampling noise of ML. At d=3 greedy and MWPM made the same choice on every syndrome. In Hot Qubits, uniform MWPM saves 67% of the 120 puzzles and noise-aware MWPM 75%, where half the pool is syndromes on which the two disagree. (An earlier version picked those puzzles by which decoder got the hidden error right, which inflated this to 48% vs 97%; we removed that bias.)

**What real hardware does to it.** Transpiled for a 156-qubit IBM Heron heavy-hex layout (degree 3, while the surface code wants degree 4), the 2-round d=3 syndrome circuit grows from 48 to 177 two-qubit gates (about 43 SWAPs) and from depth 15 to 162. Under noise built from the same chip's calibration, detectors fire with no error present 10.1% of the time, against 3.2% for the same logical circuit on all-to-all wiring with the median error rates. Per-gate noise is identical; routing alone triples the false alarms. That is the practical case for IBM's move to qLDPC codes with longer-range couplers. (Our device model has no idle decoherence, so real hardware would do worse.)

**Cosmic rays create an error floor.** With 1% bit-flips, the logical error rate falls from 1.6×10⁻³ (d=3) to 5×10⁻⁶ (d=9). Add a burst in 1% of cycles and the picture changes. 5×5 bursts leave d=9 at 2.9×10⁻⁴, about 60 times worse. Whole-chip events pin every distance at about 5×10⁻³ (the burst rate times one half). Beyond a point, more distance buys nothing; the fix has to be physical (shielding, gap engineering) or architectural.

**Statistics.** Threshold points carry Wilson 95% intervals (shown in the chart tooltips); zero observed failures is shown as "0 of N" with its upper bound, not as a zero rate. The crossing we report is a **finite-size crossing** of the smallest and largest code, not an asymptotic threshold. Human results are shown separately from Monte Carlo curves, because a few dozen puzzles cannot match 6,000 to 50,000 shots: your curve lists failures and totals per noise level with Wilson intervals, is conditioned on at least one lit check, may include hints, and in Lying Lights the decoders see all five readings while you may see fewer.

## Verification

`python -m tests.test_qec` (about 30 s) and the module self-tests check:

| Check | What is verified |
|---|---|
| Stabilizer commutation | Every X-check commutes with every Z-check (Hx·Hzᵀ = 0) |
| Logical commutation | Logical X and Z commute with all stabilizers |
| Logical anticommutation | Logical X and Z anticommute |
| GF(2) rank | n − rank(Hx) − rank(Hz) = 1 for d = 3, 5, 7: exactly one logical qubit |
| Code distance | Lightest undetectable logical X and Z have weight exactly d for d = 3, 5, 7 (min-plus DP over the syndrome space) |
| Single-qubit errors | All X, Y, Z single errors corrected at d = 3, 5 (MWPM, greedy, correlated MWPM) |
| Two-qubit errors | All 2,700 weight-2 Pauli errors corrected at d = 5 (MWPM and correlated MWPM) |
| Stabilizer invariance | Adding any stabilizer leaves the syndrome and the logical class unchanged |
| Qiskit consistency | Pauli errors injected into the Qiskit circuit, syndromes measured on Aer ancillas, equal to H·e mod 2 at d = 3, 5, 7 |
| Circuit behaviour | Noiseless memory circuit gives stable syndromes; every single circuit fault is detectable and flips at most two detectors |
| DP normalisation | Syndrome-space tables sum to 1 |
| DP consistency | d = 3 tables equal brute force over all 2⁹ bit-flip patterns and all 4⁹ = 262,144 Paulis |
| Posterior and marginals | Equal to brute force over all 4⁹ Paulis |
| Matching | Our bitmask-DP matching finds the same optimal weight as PyMatching on 1,200 syndromes |

We also play-tested the whole game with a bot that only sees what a player sees (which tiles are lit) and only acts through real mouse clicks and key presses: all eight levels to the end, the hint, extra readings, confidence, Quantum Memory for 60 cycles, keyboard play, and a 390 px phone layout, with no script errors.

## Related work and what is new here

Turning decoding into a game is not new. [Decodoku](https://arxiv.org/abs/1712.09649) (Wootton, 2017) let the public invent decoding strategies, and [a 2025 game](https://arxiv.org/abs/2506.18979) explores surface-code scheduling with reconfigurable qubits. What we add:

* puzzles whose syndromes come from **real Qiskit stabilizer circuits**, scored exactly up to stabilizer equivalence;
* a live comparison against **four decoders**, including the **exact maximum-likelihood decoder**, which turns "can a human beat MWPM?" into a measurable question, with an answer (only through Y correlations and uneven noise);
* **heat vision**, the exact posterior per qubit, as a teaching tool;
* a **personal threshold experiment**, a **posterior view of every puzzle** with luck-free decision quality and confidence calibration;
* a **survival mode** that turns real-time decoding and cosmic-ray bursts into gameplay;
* a **circuit-level error model traced through the Qiskit circuit**, and a **heavy-hex device study**, connecting the game to what makes real fault tolerance hard.

## Judging criteria, mapped

| McGill prompt | General hackathon rubric | Where |
|---|---|---|
| Qiskit (10%) | Technical execution | Qiskit circuits for every puzzle, Aer noise models, DEM traced through the circuit, transpilation to FakeFez |
| Methods (20%) | Technical execution, originality | Syndrome-space DP, correlated MWPM, bitmask-DP matching, greedy, exact ML and marginals, noise-aware MWPM, all tested against brute force or PyMatching |
| Effect (30%) | Impact | Y-correlation finding, decoder ladder, 3–9× decoder upgrade, heavy-hex false-alarm tripling, cosmic-ray error floor, luck-free decision quality |
| Presentation (40%) | Presentation | Playable game, notebook, this README |
| | Personal work | See the team section below |

## Team and use of AI

Team: Atakan, Emre, Kadir and the repository owner. *Each member: replace this line with one line on what you did (play-testing, presentation, deployment, design decisions, analysis).*

**Use of AI.** We built this project with an AI coding assistant (Anthropic's Claude, through Claude Code). It wrote most of the code and text from our instructions, and we chose the track, the direction and the features, reviewed the results, and play-tested the game. Every number in this README is reproducible with the scripts above, and the self-tests check the physics independently (syndromes against parity checks, ML and marginals against brute force, the DEM against single-fault expectations).

## Repository

```
qec/code.py        surface code geometry, parity checks, logicals (self-test: python -m qec.code)
qec/sim.py         Qiskit circuits, Aer runs, MWPM decoding, memory experiment
qec/ml.py          exact ML decoder, posterior over logical classes and error chains, marginals (self-test: python -m qec.ml)
qec/greedy.py      greedy matching decoder, our own baseline (self-test: python -m qec.greedy)
qec/dp.py          syndrome-space dynamic programming: exact optimum and exact decoder error rates
qec/correlated.py  correlated MWPM, our Y-aware two-pass decoder
qec/matching.py    exact minimum-weight matching by bitmask DP, explains MWPM in the game
qec/dem.py         circuit-level detector error model from the Qiskit circuit (self-test: python -m qec.dem)
scripts/           level generator, threshold sweep, decoder ladder (greedy / MWPM / ML), heavy-hex device study, cosmic rays + memory lifetimes
tests/test_qec.py  end-to-end checks
game/index.html    the game: a single page, no build step, data in levels.js / threshold.js / ml_gap.js / device.js / cosmic.js / exact.js
notebooks/         presentation notebook
results/           raw sweep data
```

## Limitations and next steps

* The device study uses Pauli noise from calibration data, with no T1/T2 idling. Running the same circuit on real IBM hardware through Qiskit Runtime is the natural next step.
* Exact ML does not scale past d=5. Tensor-network contraction (the third decoder in the prompt) is the upgrade path, and would let level 4 and 5 puzzles carry ML labels too.
* Human-vs-decoder statistics are currently kept per browser (localStorage). A shared leaderboard would turn the game into a data source for comparing human and machine decoders.

## License

MIT. Built with [Qiskit](https://www.ibm.com/quantum/qiskit), [Qiskit Aer](https://github.com/Qiskit/qiskit-aer) and [PyMatching](https://github.com/oscarhiggott/PyMatching).

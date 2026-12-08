# Link rate decides the signature scheme

Code, measurement data and paper sources for:

> M. Prakash, P. Singh, P. Ashwini, G. Punnam Chander,
> *Link rate decides the signature scheme: measured post-quantum handshake cost
> on constrained IoT radios*, submitted to **Ad Hoc Networks**, 2026.

Everything in the paper — every number, every figure, every table — is produced
by the scripts in this repository from the data in `results/`. Nothing is typed
in by hand.

## What the paper does

We execute eight complete post-quantum authenticated key exchanges in portable
C, record the exact bytes of every message flight, and price the constrained
side from measured Cortex-M4 cycle counts. Four results follow:

1. Estimating device cost by scaling one benchmark by a single constant cannot
   be repaired by calibrating that constant. Across 36 measured primitives the
   best possible constant still carries a worst-case error of at least 178 %.
2. Handshake delivery over a bursty channel with both link-layer and
   application-layer retransmission has an exact solution.
3. The rate at which two schemes cost the same is the bits the compact one
   saves divided by the seconds it pays. A threshold exists only where the
   compact design is the costlier to run — when the node signs, never when it
   only verifies.
4. Energy yields a second, higher threshold. IEEE 802.15.4 falls between the
   two, so the faster scheme and the leaner one differ.

## Layout

```
python/      analysis and measurement scripts
results/     CSV outputs and run logs (42 files)
```

The manuscript itself is under review and is not included here. It will be
added, together with the scripts that typeset it, once the paper appears.

## Requirements

Python 3.11 or later, with `numpy`. Nothing else. No GPU, no machine-learning
framework, no hardware beyond a desktop machine:

```
pip install numpy
```

The Cortex-M4 cycle counts and stack measurements are **not** re-measured here.
They are taken from the public
[pqm4](https://github.com/mupq/pqm4) project's `benchmarks.csv`, and the
handshake implementations build on
[PQClean](https://github.com/PQClean/PQClean). Both are cited in the paper.

## Reproducing the paper's numbers

Each script writes to `results/` and prints the figures that appear in the
text. Run them in this order:

| Step | Script | Produces |
|---|---|---|
| 1 | `python/pqm4_variants.py` | per-(scheme, implementation, operation) speed and stack |
| 2 | `python/device_model.py` | device cost model from the cycle counts |
| 3 | `python/kappa_sweep.py` | the single-constant bound and its worst-case error |
| 4 | `python/link_theory.py` | exact handshake delivery over the Gilbert–Elliott channel |
| 5 | `python/crossover.py` | the closed-form link-rate threshold |
| 6 | `python/energy.py` | the energy threshold and battery lifetimes |
| 7 | `python/level5.py` | the same analysis at NIST level 5 |
| 8 | `python/memory_analysis.py` | peak RAM by role and implementation |
| 9 | `python/verify_closed_form.py` | checks the closed forms against simulation |

## A note on one correction

An earlier version of our own simulation reported 83 configurations as never
completing the handshake. They do complete. The figure was an artefact of
reading 40-replication rows as if they were single runs. `correct_results.py`
documents and repairs this, and the paper states it explicitly rather than
quietly dropping it.

## License

MIT for the code (see `LICENSE`). The measurement data in `results/` is
released under CC BY 4.0.

## Contact

Mangali Prakash — prakash.m@srmap.edu.in
Department of Computer Science and Engineering,
SRM University-AP, Amaravati 522 240, Andhra Pradesh, India

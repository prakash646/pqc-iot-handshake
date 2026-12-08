"""Device-side cost from measured Cortex-M4 cycle counts.

This replaces the single global kappa of the earlier model. Instead of scaling
one x86 benchmark by one constant, each primitive carries its own measured cost
from pqm4 (github.com/mupq/pqm4, benchmarks.csv), and the handshake cost is
assembled from the operation composition in op_composition.py.

Two things are not primitives and so are not in pqm4: the SHAKE256 transcript
hashing, key derivation and finished messages, and the buffer copies. Those are
the residual between the x86 cycles handshake.c recorded and the x86 cost of
the primitives alone -- a median of about 4% of the total. The residual is
carried across to the device with a scaling factor derived from SPHINCS+, whose
runtime is almost entirely hashing, so its measured-to-x86 ratio is the ratio
for hash-dominated portable C. pqm4 benchmarks the SHA-2 parameter sets while
our transcript uses SHAKE256; for a term this size the difference does not
matter, and the sensitivity sweep covers it either way.
"""
import csv, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from op_composition import cycles as prim_cycles, COMP

R = os.path.join(os.path.dirname(__file__), '..', 'results')

_m4 = None      # {(scheme, op): measured Cortex-M4 cycles}
_x86 = None     # {(scheme, op): median x86 cycles}
_sym = None     # x86 -> M4 scaling factor for hash-dominated code


def _load():
    global _m4, _x86, _sym
    if _m4 is not None:
        return
    _m4 = {}
    for r in csv.DictReader(open(f'{R}/pqm4_cycles.csv')):
        _m4[(r['scheme'], r['op'])] = float(r['cycles_mean'])
    _x86 = {}
    for r in csv.DictReader(open(f'{R}/bench_cycles.csv')):
        if r['scheme'].startswith('#'):
            continue
        _x86[(r['scheme'], r['op'])] = float(r['median'])
    # hashing scale factor from SPHINCS+, which is essentially all hashing
    _sym = _m4[('SPHINCS+-128f', 'sign')] / _x86[('SPHINCS+-128f', 'sign')]


def sym_factor():
    _load()
    return _sym


def m4_table():
    _load()
    return dict(_m4)


def device_cycles(variant, kem, sig, side, recorded_x86):
    """Measured Cortex-M4 cycles for one side of one handshake.

    recorded_x86 is that side's total from handshake.csv; the part of it not
    accounted for by the primitives is the symmetric work, carried across with
    the hashing scale factor.
    """
    _load()
    prim_x86 = prim_cycles(variant, kem, sig, _x86, side)
    residual = max(recorded_x86 - prim_x86, 0.0)
    return prim_cycles(variant, kem, sig, _m4, side) + residual * _sym


def sign_cycles_m4(scheme):
    """(mean, min, max) measured signing cycles, or None if not a signature scheme."""
    _load()
    k = (scheme, 'sign')
    return _m4.get(k)


_SPREAD = None   # {(scheme, 'sign'): (mean, min, max)}


def _spread():
    global _SPREAD
    if _SPREAD is None:
        _SPREAD = {}
        for r in csv.DictReader(open(f'{R}/pqm4_cycles.csv')):
            if r['op'] == 'sign':
                _SPREAD[r['scheme']] = (float(r['cycles_mean']),
                                        float(r['cycles_min']),
                                        float(r['cycles_max']))
    return _SPREAD


def sign_sampler(scheme, rng):
    """Draw one signing cost in measured Cortex-M4 cycles.

    Our own x86 per-signature samples cannot be rescaled onto the device: they
    were taken on a loaded multi-user machine and their range (after rescaling,
    23 thousand to 71 million cycles for ML-DSA-44) is dominated by scheduler
    noise, not by the algorithm. pqm4 measures on bare metal with no operating
    system, so its spread is the algorithm's own.

    ML-DSA rejects and retries, and pqm4 reports it over 1000 executions, so the
    cost is modelled as a geometric number of attempts: the minimum is one
    attempt and the success probability is set so the mean matches. Falcon and
    SPHINCS+ are reported over only 10 executions, which cannot characterise a
    tail, so they are drawn at the measured mean and the absence of a tail for
    them is recorded as a limitation rather than claimed as a result.
    """
    sp = _spread()
    if scheme not in sp:
        return 0.0
    mean, mn, mx = sp[scheme]
    if not scheme.startswith('ML-DSA'):
        return mean
    per_attempt = mn                      # one attempt = the observed minimum
    p = min(max(per_attempt / mean, 1e-6), 1.0)
    n = rng.geometric(p)
    return per_attempt * n


def sign_tail_is_characterised(scheme):
    """True where pqm4's execution count is large enough to show a tail."""
    return scheme.startswith('ML-DSA')

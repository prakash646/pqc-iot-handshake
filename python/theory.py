"""theory.py - closed-form results behind the numerical models.

Three things that were previously computed numerically are derived here and
checked against the simulation that produced them:

  1. kappa_bound()     The single-scaling-constant model cannot be repaired by
                       choosing the constant better. The minimax constant is the
                       geometric mean of the per-primitive ratios and its
                       worst-case relative error is sqrt(kmax/kmin) - 1.

  2. crossover_rate()  The link rate at which two signature schemes cost the
                       same is a ratio of two measured quantities: bits saved by
                       the smaller handshake over seconds paid in extra compute
                       and framing. No sweep is needed, and the sign of the
                       denominator says whether a threshold exists at all.

  3. ge_matrices()     Because the Gilbert-Elliott good state is lossless, every
                       transmission failure leaves the chain in the bad state.
                       The per-fragment transfer operator is therefore exact.

Everything here is arithmetic on the measured CSVs. No ML/DL, no new hardware.
"""
import csv, math, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R = os.path.join(HERE, '..', 'results')

import device_model as DM
from op_composition import COMP

DEV_HZ = 64e6
X86_HZ = 2.1e9

# scaled-802.15.4 constants, identical to crossover.py
BASE_RATE = 250e3
BASE_PER_BYTE = 32e-6
FIXED = 1.12e-3 + 0.128e-3 + 0.736e-3

# Gilbert-Elliott parameters, identical to link_model.Chan
P_GB, P_BG = 0.02, 0.10


# --------------------------------------------------------------------------
# 1. the scaling-constant bound
# --------------------------------------------------------------------------
def primitive_ratios():
    """kappa_s = (measured Cortex-M4 cycles) / (recorded x86 cycles), per primitive."""
    m4 = DM.m4_table()
    x86 = {}
    for r in csv.DictReader(open(f'{R}/bench_cycles.csv')):
        if r['scheme'].startswith('#'):
            continue
        x86[(r['scheme'], r['op'])] = float(r['median'])
    return {k: m / x86[k] for k, m in m4.items() if k in x86 and x86[k] > 0}


def kappa_bound(ratios=None):
    """Minimax single constant and the error floor it cannot beat.

    Predicting device cost as kappa * (x86 cost) when the true per-primitive
    ratio is kappa_s gives multiplicative error kappa / kappa_s. Over a set of
    primitives the worst case is minimised by kappa* = sqrt(kmin * kmax), the
    geometric mean of the extremes, because that is the only value equidistant
    from both ends on a log scale. The resulting worst-case ratio is
    sqrt(kmax / kmin) in both directions.
    """
    ratios = ratios or primitive_ratios()
    vals = np.array(sorted(ratios.values()))
    kmin, kmax = float(vals[0]), float(vals[-1])
    return dict(kmin=kmin, kmax=kmax, spread=kmax / kmin,
                k_star=math.sqrt(kmin * kmax),
                worst_rel_err=math.sqrt(kmax / kmin) - 1.0,
                n=len(vals), median=float(np.median(vals)),
                argmin=min(ratios, key=ratios.get),
                argmax=max(ratios, key=ratios.get))


def verify_kappa_bound(ratios=None):
    """Check the bound numerically: no constant does better than worst_rel_err."""
    ratios = ratios or primitive_ratios()
    b = kappa_bound(ratios)
    vals = np.array(list(ratios.values()))
    grid = np.exp(np.linspace(math.log(b['kmin']), math.log(b['kmax']), 20001))
    err = np.array([max(np.maximum(k / vals, vals / k)) - 1.0 for k in grid])
    i = int(np.argmin(err))
    return dict(best_numeric_k=float(grid[i]), best_numeric_err=float(err[i]),
                predicted_k=b['k_star'], predicted_err=b['worst_rel_err'])


# --------------------------------------------------------------------------
# 2. the crossover rate
# --------------------------------------------------------------------------
def frames_154(nbytes):
    """6LoWPAN fragmentation; returns on-air byte count of each frame."""
    n = nbytes + 11
    return [min(99, n - i) + 5 + 23 + 6 for i in range(0, n, 99)]


def handshake_shape(flight_sizes):
    """(A, K): total on-air bytes and total frames across all flights."""
    A = K = 0
    for sz in flight_sizes:
        fr = frames_154(sz)
        A += sum(fr)
        K += len(fr)
    return A, K


def compute_seconds(row, device_is_initiator):
    """G: total compute time of one handshake, both sides, deterministic.

    The constrained side is costed from measured Cortex-M4 cycles at DEV_HZ; the
    peer from its recorded x86 cycles at X86_HZ. Signing is taken at the pqm4
    mean, so this is an expectation, not a sample.
    """
    side = 'initiator' if device_is_initiator else 'responder'
    rec = row.client_cycles_med if device_is_initiator else row.server_cycles_med
    peer = row.server_cycles_med if device_is_initiator else row.client_cycles_med
    dev_cyc = DM.device_cycles(row.variant, row.kem, row.sig, side, rec)
    return dev_cyc / DEV_HZ + peer / X86_HZ


def flights_of(row):
    return [m for m in (row.msg1, row.msg2, row.msg3, row.msg4) if m > 0]


def crossover_rate(row_a, row_b, device_is_initiator):
    """Link rate at which designs A and B cost the same, in bits per second.

    Total latency of a lossless scaled-802.15.4 handshake is affine in the
    per-byte airtime p:

        T(p) = p * A + FIXED * K + G

    with A the on-air bytes, K the frame count and G the compute time. Equating
    the two designs and substituting p = 8 / r gives

        r* = 8 * (A_a - A_b) / [ (G_b - G_a) + FIXED * (K_b - K_a) ].

    The numerator is the airtime the smaller handshake saves; the denominator is
    the compute and framing it pays for that saving. A finite positive crossover
    therefore exists if and only if the two have the same sign - that is, if and
    only if the design with the smaller handshake is the more expensive one to
    run. Where one design is both smaller and cheaper it wins at every rate.
    """
    A_a, K_a = handshake_shape(flights_of(row_a))
    A_b, K_b = handshake_shape(flights_of(row_b))
    G_a = compute_seconds(row_a, device_is_initiator)
    G_b = compute_seconds(row_b, device_is_initiator)
    num = 8.0 * (A_a - A_b)
    den = (G_b - G_a) + FIXED * (K_b - K_a)
    exists = den != 0 and num != 0 and (num > 0) == (den > 0)
    return dict(rate_bps=(num / den) if den else float('inf'), exists=exists,
                bits_saved=num, seconds_paid=den,
                A_a=A_a, A_b=A_b, K_a=K_a, K_b=K_b, G_a=G_a, G_b=G_b)


def latency_at(row, device_is_initiator, rate_bps):
    """Closed-form lossless latency at an arbitrary PHY rate."""
    A, K = handshake_shape(flights_of(row))
    return (8.0 / rate_bps) * A + FIXED * K + compute_seconds(row, device_is_initiator)


# --------------------------------------------------------------------------
# 3. the Gilbert-Elliott fragment operator
# --------------------------------------------------------------------------
def ge_matrices(avg_loss, retries):
    """Exact per-fragment transfer operator for the simulated channel.

    The chain advances one step per transmission attempt: it transitions first,
    then the frame is lost with probability l_s of the new state. The good state
    is lossless (l_G = 0), so a loss can only occur in the bad state and the
    chain is therefore in the bad state immediately after any loss. Writing
    q_s = P(s -> B) * l_B for the probability that an attempt begun in state s
    is lost, a fragment allowed R retries is dropped with probability
    q_s * q_B^R, and every retry after the first begins in state B.

    Returns (S, f, E) with state order (G, B):
        S[s, s'] = P(fragment delivered, chain left in s' | chain entered in s)
        f[s]     = P(fragment dropped after all R+1 attempts | entered in s)
        E[s]     = E[attempts spent on the fragment | entered in s]
    """
    l_b = min(1.0, avg_loss * 6.0)       # stationary P(bad) = 1/6, so mean loss = l_b/6
    P = np.array([[1 - P_GB, P_GB], [P_BG, 1 - P_BG]])
    q = np.array([P[0, 1] * l_b, P[1, 1] * l_b])        # q_G, q_B
    qB = q[1]

    def landing(u):
        """Unnormalised exit distribution of a successful attempt begun in u."""
        return np.array([P[u, 0], P[u, 1] * (1 - l_b)])

    S = np.zeros((2, 2))
    f = np.zeros(2)
    E = np.zeros(2)
    for s in (0, 1):
        S[s] += landing(s)
        E[s] += 1.0
        pr = q[s]
        for _ in range(retries):
            S[s] += pr * landing(1)
            E[s] += pr
            pr *= qB
        f[s] = q[s] * qB ** retries
    return S, f, E


def ge_stationary():
    """Stationary distribution of the Gilbert-Elliott chain, (G, B)."""
    return np.array([P_BG, P_GB]) / (P_GB + P_BG)


if __name__ == '__main__':
    import pandas as pd

    print('=' * 72)
    print('1. the scaling-constant bound')
    print('=' * 72)
    rt = primitive_ratios()
    b = kappa_bound(rt)
    print(f'  primitives compared          {b["n"]}')
    print(f'  smallest ratio               {b["kmin"]:.4f}   {b["argmin"]}')
    print(f'  largest ratio                {b["kmax"]:.4f}   {b["argmax"]}')
    print(f'  median ratio                 {b["median"]:.4f}')
    print(f'  spread kmax/kmin             {b["spread"]:.3f}')
    print(f'  minimax constant k*          {b["k_star"]:.4f}')
    print(f'  worst-case relative error    {100*b["worst_rel_err"]:.1f}%')
    v = verify_kappa_bound(rt)
    print(f'  numerical search, 20001 candidates:')
    print(f'    best constant found        {v["best_numeric_k"]:.4f}   (predicted {v["predicted_k"]:.4f})')
    print(f'    its worst-case error       {100*v["best_numeric_err"]:.1f}%   (predicted {100*v["predicted_err"]:.1f}%)')

    print()
    print('=' * 72)
    print('2. the crossover rate, closed form vs the 34-point sweep')
    print('=' * 72)
    hs = pd.read_csv(f'{R}/handshake.csv')
    hs = hs[hs.kem == 'ML-KEM-512']
    sweep = pd.read_csv(f'{R}/crossover.csv')
    print(f'  {"variant":<10}{"node":<11}{"closed form":>14}{"sweep":>14}   threshold')
    print('  ' + '-' * 66)
    for variant in ('SIG-raw', 'SIG-cert', 'MUT-raw', 'MUT-cert'):
        for dev_init in (True, False):
            r_m = hs[(hs.variant == variant) & (hs.sig == 'ML-DSA-44')]
            r_f = hs[(hs.variant == variant) & (hs.sig == 'Falcon-512')]
            if r_m.empty or r_f.empty:
                continue
            c = crossover_rate(r_m.iloc[0], r_f.iloc[0], dev_init)
            node = 'initiator' if dev_init else 'responder'
            g = sweep[(sweep.variant == variant) & (sweep.device == node)].sort_values('rate_bps')
            lr, lq = np.log10(g.rate_bps.values), np.log10(g.ratio.values)
            idx = np.where(np.diff(np.sign(lq)) != 0)[0]
            if len(idx):
                i = idx[0]
                x = lr[i] + (0 - lq[i]) * (lr[i + 1] - lr[i]) / (lq[i + 1] - lq[i])
                sw = f'{10**x/1e3:,.1f} kbps'
            else:
                sw = 'none'
            cf = f'{c["rate_bps"]/1e3:,.1f} kbps' if c['exists'] else 'none'
            print(f'  {variant:<10}{node:<11}{cf:>14}{sw:>14}   '
                  f'{"exists" if c["exists"] else "no crossover"}')

    print()
    print('  mechanism, SIG-raw with the node as responder (it signs):')
    r_m = hs[(hs.variant == 'SIG-raw') & (hs.sig == 'ML-DSA-44')].iloc[0]
    r_f = hs[(hs.variant == 'SIG-raw') & (hs.sig == 'Falcon-512')].iloc[0]
    c = crossover_rate(r_m, r_f, False)
    print(f'    on-air bytes   ML-DSA {c["A_a"]:>7,}   Falcon {c["A_b"]:>7,}')
    print(f'    frames         ML-DSA {c["K_a"]:>7}   Falcon {c["K_b"]:>7}')
    print(f'    compute        ML-DSA {c["G_a"]*1e3:>7.1f} ms  Falcon {c["G_b"]*1e3:>7.1f} ms')
    print(f'    bits saved by Falcon        {c["bits_saved"]:>12,.0f} bits')
    print(f'    seconds Falcon pays for it  {c["seconds_paid"]*1e3:>12.2f} ms')
    print(f'    ratio = crossover rate      {c["rate_bps"]/1e3:>12,.1f} kbps')

    print()
    print('=' * 72)
    print('3. the Gilbert-Elliott fragment operator')
    print('=' * 72)
    pi = ge_stationary()
    print(f'  stationary distribution (G, B) = ({pi[0]:.4f}, {pi[1]:.4f})')
    for avg in (0.05, 0.10):
        S, f, E = ge_matrices(avg, retries=3)
        l_b = min(1.0, avg * 6.0)
        print(f'  avg loss {avg:.2f}  ->  l_B = {l_b:.2f}, '
              f'q_G = {P_GB*l_b:.4f}, q_B = {(1-P_BG)*l_b:.4f}')
        print(f'    fragment dropped after 4 attempts   from G {f[0]:.3e}   from B {f[1]:.3e}')
        print(f'    expected attempts per fragment      from G {E[0]:.4f}   from B {E[1]:.4f}')

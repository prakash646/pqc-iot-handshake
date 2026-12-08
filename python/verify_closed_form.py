"""verify_closed_form.py - two checks the paper's claims rest on.

A. The crossover expression is exact, not a fit. Run the sweep with the signing
   cost held at the pqm4 mean instead of drawn from the rejection-sampling model
   and the simulated crossing must land on the closed form to full precision.
   The gap against the stochastic sweep is then attributable, and quantifiable,
   as the difference between the median and the mean of the signing law.

B. What the analysis costs. The simulation evaluates one configuration in
   O(replications * fragments * attempts); the analysis evaluates it in a fixed
   number of 2x2 matrix products. Both are timed over the same sweep.

Output: results/closed_form_check.csv
"""
import os, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R = os.path.join(HERE, '..', 'results')

import device_model as DM
import link_model as LM
import link_theory as LT
import theory as TH

VARIANTS = ('SIG-raw', 'SIG-cert', 'MUT-raw', 'MUT-cert')


def deterministic_sign(scheme, rng):
    """Signing held at the measured mean: removes the only source of randomness."""
    sp = DM._spread()
    return sp[scheme][0] if scheme in sp else 0.0


def sim_latency(row, dev_init, rate_bps, seed=7):
    """One lossless handshake over scaled 802.15.4, as crossover.py measures it."""
    per_byte = 8.0 / rate_bps
    LM.LINKS['__v__'] = dict(frames=LM.frames_154,
                             t=lambda onair, pb=per_byte: onair * pb + TH.FIXED,
                             link_retries=3, app_timeout=2.0, app_retx=4,
                             duty=None, per_event=None)
    LM.rng = np.random.default_rng(seed)
    fl, comp = LM.per_flight_compute(row, dev_init, None, 0)
    ok, t, _ = LM.handshake('__v__', fl, comp, LM.Chan(0.0, False), False)
    return t if ok else float('nan')


def bisect_crossing(r_a, r_b, dev_init, lo=1e2, hi=1e9):
    """Locate the simulated crossing by bisection on log rate."""
    g = lambda r: sim_latency(r_a, dev_init, r) - sim_latency(r_b, dev_init, r)
    if g(lo) * g(hi) > 0:
        return None
    for _ in range(200):
        mid = float(np.sqrt(lo * hi))
        if g(lo) * g(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return float(np.sqrt(lo * hi))


def part_a():
    hs = pd.read_csv(f'{R}/handshake.csv')
    hs = hs[hs.kem == 'ML-KEM-512']
    sweep = pd.read_csv(f'{R}/crossover.csv')

    print('=' * 88)
    print('A. closed-form crossover vs a deterministic simulation of the same model')
    print('=' * 88)
    print(f'{"variant":<10}{"node":<11}{"closed form":>14}{"determ. sim":>14}'
          f'{"rel err":>10}{"stochastic sweep":>19}')
    print('-' * 88)

    orig = DM.sign_sampler
    DM.sign_sampler = deterministic_sign          # freeze the signing law
    out = []
    try:
        for variant in VARIANTS:
            for dev_init in (True, False):
                a = hs[(hs.variant == variant) & (hs.sig == 'ML-DSA-44')]
                b = hs[(hs.variant == variant) & (hs.sig == 'Falcon-512')]
                if a.empty or b.empty:
                    continue
                a, b = a.iloc[0], b.iloc[0]
                c = TH.crossover_rate(a, b, dev_init)
                node = 'initiator' if dev_init else 'responder'
                if not c['exists']:
                    print(f'{variant:<10}{node:<11}{"none":>14}{"none":>14}'
                          f'{"-":>10}{"none":>19}')
                    continue
                sim = bisect_crossing(a, b, dev_init)
                rel = (c['rate_bps'] - sim) / sim * 100 if sim else float('nan')
                g = sweep[(sweep.variant == variant) & (sweep.device == node)].sort_values('rate_bps')
                lr, lq = np.log10(g.rate_bps.values), np.log10(g.ratio.values)
                idx = np.where(np.diff(np.sign(lq)) != 0)[0]
                sw = '-'
                if len(idx):
                    i = idx[0]
                    x = lr[i] + (0 - lq[i]) * (lr[i + 1] - lr[i]) / (lq[i + 1] - lq[i])
                    sw = f'{10**x/1e3:,.1f} kbps'
                print(f'{variant:<10}{node:<11}{c["rate_bps"]/1e3:>11,.2f} k'
                      f'{sim/1e3:>12,.2f} k{rel:>9.4f}%{sw:>19}')
                out.append(dict(variant=variant, node=node, closed=c['rate_bps'],
                                determ=sim, rel_err=rel, stochastic=sw))
    finally:
        DM.sign_sampler = orig

    print()
    print('the gap against the stochastic sweep, explained:')
    sp = DM._spread()
    mean, mn, mx = sp['ML-DSA-44']
    p = mn / mean
    k = int(np.ceil(np.log(0.5) / np.log(1 - p)))
    print(f'  ML-DSA-44: one attempt {mn:,.0f} cyc, mean {mean:,.0f} cyc, p = {p:.4f}')
    print(f'    median attempts = {k}, so median cost = {k*mn:,.0f} cyc '
          f'= {k*mn/mean:.3f} of the mean')
    print(f'    the sweep takes a median over draws, so it understates '
          f'ML-DSA signing by {(1-k*mn/mean)*100:.1f}%')
    print(f'    at 64 MHz that is {(mean-k*mn)/64e6*1e3:.2f} ms of device time')
    print(f'    r* has unit elasticity in the compute difference, so the shift in '
          f'r* is that time divided by `seconds paid`')
    return pd.DataFrame(out)


def part_b():
    hs = pd.read_csv(f'{R}/handshake.csv')
    sim = pd.read_csv(f'{R}/link_results.csv')
    sim = sim[~sim.selective].drop_duplicates(
        subset=['variant', 'kem', 'sig', 'link', 'loss', 'burst'])

    print()
    print('=' * 88)
    print('B. cost of evaluating the sweep')
    print('=' * 88)

    configs = []
    for _, s in sim.iterrows():
        h = hs[(hs.variant == s.variant) & (hs.kem == s.kem) & (hs.sig == s.sig)]
        if h.empty:
            continue
        h = h.iloc[0]
        configs.append((s.link, [m for m in (h.msg1, h.msg2, h.msg3, h.msg4) if m > 0],
                        s.loss, bool(s.burst)))

    t0 = time.perf_counter()
    for link, fl, loss, burst in configs:
        LT.handshake_analysis(link, fl, [0.0] * len(fl), loss, burst)
    t_an = time.perf_counter() - t0

    LM.rng = np.random.default_rng(1)
    t0 = time.perf_counter()
    for link, fl, loss, burst in configs:
        LM.handshake(link, fl, [0.0] * len(fl), LM.Chan(loss, burst), False)
    t_one = time.perf_counter() - t0

    print(f'  configurations                     {len(configs)}')
    print(f'  analysis, whole sweep              {t_an*1e3:,.1f} ms '
          f'({t_an/len(configs)*1e6:,.0f} us each)')
    print(f'  simulation, one replication each   {t_one*1e3:,.1f} ms')
    print(f'  simulation at 300 replications     {t_one*300:,.1f} s (extrapolated)')
    print(f'  simulation at 2000 replications    {t_one*2000:,.1f} s (extrapolated)')
    print(f'  speed-up at 300 / 2000             {t_one*300/t_an:,.0f}x / '
          f'{t_one*2000/t_an:,.0f}x')
    return dict(n=len(configs), t_analysis=t_an, t_sim_1=t_one)


if __name__ == '__main__':
    a = part_a()
    a.to_csv(f'{R}/closed_form_check.csv', index=False)
    part_b()
    print()
    print('written: results/closed_form_check.csv')

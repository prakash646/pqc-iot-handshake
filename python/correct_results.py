"""correct_results.py - replace under-sampled simulated rows with exact values.

link_model.py runs 40 replications instead of 300 wherever a handshake exceeds
12 kB on a LoRaWAN link. At 40 replications a true completion probability of a
few per cent is reported as zero more often than not, so those rows support
claims of the form "never completes" that the data do not actually support.

For non-selective retransmission the exact value is available from
link_theory.handshake_analysis, so every such row is replaced. Selective repeat
is outside the closed form, so those rows are re-simulated at a higher
replication count instead.

Outputs results/link_results_corrected.csv and a report of which claims change.
"""
import os, sys, time, zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R = os.path.join(HERE, '..', 'results')

import link_model as LM
import link_theory as LT

SEL_RUNS = int(os.environ.get('SEL_RUNS', '1000'))


def flights(hs, variant, kem, sig):
    h = hs[(hs.variant == variant) & (hs.kem == kem) & (hs.sig == sig)].iloc[0]
    return [m for m in (h.msg1, h.msg2, h.msg3, h.msg4) if m > 0]


def main():
    hs = pd.read_csv(f'{R}/handshake.csv')
    sim = pd.read_csv(f'{R}/link_results.csv')
    out = sim.copy()
    out['source'] = 'simulation'

    # ---- 1. every non-selective row gets the exact value
    cache = {}
    n_exact = 0
    for i, s in sim.iterrows():
        if s.selective:
            continue
        key = (s.variant, s.kem, s.sig, s.link, s.loss, bool(s.burst))
        if key not in cache:
            cache[key] = LT.handshake_analysis(
                s.link, flights(hs, s.variant, s.kem, s.sig),
                [0.0] * 4, s.loss, bool(s.burst))
        a = cache[key]
        out.at[i, 'success'] = a['success']
        out.at[i, 'airtime_mean'] = a['airtime']
        out.at[i, 'source'] = 'analysis'
        n_exact += 1

    # ---- 2. every under-sampled row is re-simulated.
    # The closed form gives completion probability and airtime but not latency,
    # which also carries compute, application back-off and the duty cycle, so
    # the latency columns can only be fixed by sampling more. Selective repeat
    # is outside the closed form entirely, so its completion probability comes
    # from here too.
    todo = sim[sim.runs == 40].drop_duplicates(
        subset=['variant', 'kem', 'sig', 'link', 'loss', 'burst', 'selective', 'device'])
    print(f'non-selective rows replaced by the closed form : {n_exact}')
    print(f'under-sampled rows to re-simulate              : {len(todo)}'
          f'  at {SEL_RUNS} replications')
    t0 = time.perf_counter()
    for j, (_, s) in enumerate(todo.iterrows(), 1):
        row = hs[(hs.variant == s.variant) & (hs.kem == s.kem) &
                 (hs.sig == s.sig)].iloc[0]
        dev_init = (s.device == 'initiator')
        LM.rng = np.random.default_rng(zlib.crc32(
            f'{s.variant}|{s.kem}|{s.sig}|{s.link}|{s.loss}|{s.burst}|'
            f'{s.selective}|{s.device}'.encode()))
        ok, lats, airs = 0, [], []
        for _ in range(SEL_RUNS):
            fl, comp = LM.per_flight_compute(row, dev_init, None, 0)
            o, t, a = LM.handshake(s.link, fl, comp,
                                   LM.Chan(s.loss, bool(s.burst)), bool(s.selective))
            ok += o
            airs.append(a)
            if o:
                lats.append(t)
        m = ((out.variant == s.variant) & (out.kem == s.kem) & (out.sig == s.sig) &
             (out.link == s.link) & (out.loss == s.loss) &
             (out.burst == bool(s.burst)) & (out.selective == bool(s.selective)) &
             (out.device == s.device))
        out.loc[m, 'runs'] = SEL_RUNS
        out.loc[m, 'lat_med'] = float(np.median(lats)) if lats else np.nan
        out.loc[m, 'lat_p95'] = float(np.percentile(lats, 95)) if lats else np.nan
        if s.selective:
            out.loc[m, 'success'] = ok / SEL_RUNS
            out.loc[m, 'airtime_mean'] = float(np.mean(airs))
            out.loc[m, 'source'] = 'simulation (re-run)'
        else:
            out.loc[m, 'source'] = 'analysis; latency re-simulated'
        if j % 10 == 0 or j == len(todo):
            print(f'  [{j:>3}/{len(todo)}] {time.perf_counter()-t0:,.0f}s elapsed')

    out.to_csv(f'{R}/link_results_corrected.csv', index=False)

    # ---- 3. which claims change
    key = ['variant', 'kem', 'sig', 'link', 'loss', 'burst', 'selective', 'device']
    a = sim.set_index(key).success
    b = out.set_index(key).success
    j = pd.DataFrame({'old': a, 'new': b}).dropna()
    flipped = j[(j.old == 0) & (j.new > 0)]
    fl2 = flipped.reset_index().drop_duplicates(
        subset=['variant', 'kem', 'sig', 'link', 'loss', 'burst', 'selective'])
    print()
    print('=' * 86)
    print(f'configurations the simulation reported as never completing, '
          f'that in fact do: {len(fl2)}')
    print('=' * 86)
    if len(fl2):
        print(f'{"variant":<10}{"sig":<14}{"link":<11}{"loss":>5}{"brst":>5}'
              f'{"sel":>5}{"reported":>10}{"actual":>9}')
        print('-' * 86)
        for _, r in fl2.sort_values('new', ascending=False).iterrows():
            print(f'{r.variant:<10}{r.sig:<14}{r.link:<11}{r.loss:>5.2f}'
                  f'{"Y" if r.burst else "N":>5}{"Y" if r.selective else "N":>5}'
                  f'{0.0:>10.4f}{r.new:>9.4f}')
    print()
    worst = (j.new - j.old).abs().max()
    print(f'largest change in completion probability anywhere: {worst:.4f}')
    print(f'written: results/link_results_corrected.csv')


if __name__ == '__main__':
    main()

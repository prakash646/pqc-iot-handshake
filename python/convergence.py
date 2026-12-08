"""convergence.py - is the residual disagreement the analysis or the simulation?

link_model.py runs only 40 replications for configurations whose handshakes
exceed 12 kB on a LoRaWAN link, because each run takes minutes of wall time.
Those are exactly the configurations where the analysis and the simulation
disagree most. If the disagreement is Monte-Carlo noise then re-running the same
configurations for many more replications must move the simulation towards the
analysis, not the analysis towards the simulation.

This re-simulates the worst offenders at 2000 replications and reports the gap
in units of the simulation's own standard error.

Output: results/convergence.csv
"""
import os, sys, zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R = os.path.join(HERE, '..', 'results')

import link_model as LM


def simulate(variant, kem, sig, link, loss, burst, runs, seed):
    hs = pd.read_csv(f'{R}/handshake.csv')
    h = hs[(hs.variant == variant) & (hs.kem == kem) & (hs.sig == sig)].iloc[0]
    flights = [m for m in (h.msg1, h.msg2, h.msg3, h.msg4) if m > 0]
    comp = [0.0] * len(flights)
    LM.rng = np.random.default_rng(seed)
    airs, oks = [], 0
    for _ in range(runs):
        ok, _t, a = LM.handshake(link, flights, comp, LM.Chan(loss, burst), False)
        airs.append(a)
        oks += ok
    airs = np.array(airs)
    return dict(mean=airs.mean(), sem=airs.std(ddof=1) / np.sqrt(runs),
                success=oks / runs, runs=runs)


def main(runs=2000, top=8):
    df = pd.read_csv(f'{R}/analysis_vs_sim.csv')
    df['air_err'] = (df.th_air - df.sim_air) / df.sim_air * 100
    df = df.drop_duplicates(subset=['variant', 'kem', 'sig', 'link', 'loss', 'burst'])
    worst = df.reindex(df.air_err.abs().sort_values(ascending=False).index).head(top)

    print('=' * 100)
    print(f're-simulating the {top} largest disagreements at {runs} replications')
    print('=' * 100)
    print(f'{"variant":<9}{"sig":<14}{"link":<11}{"loss":>5}{"brst":>5}'
          f'{"analysis":>10}{"sim(40)":>10}{"err%":>8}'
          f'{"sim(n)":>11}{"+-sem":>8}{"err%":>8}{"within":>8}')
    print('-' * 100)
    rows = []
    for _, r in worst.iterrows():
        s = simulate(r.variant, r.kem, r.sig, r.link, r.loss, bool(r.burst),
                     runs=runs, seed=zlib.crc32(f'{r.variant}{r.sig}{r.link}'.encode()))
        err_old = (r.th_air - r.sim_air) / r.sim_air * 100
        err_new = (r.th_air - s['mean']) / s['mean'] * 100
        nsig = abs(r.th_air - s['mean']) / s['sem'] if s['sem'] > 0 else 0.0
        print(f'{r.variant:<9}{r.sig:<14}{r.link:<11}{r.loss:>5.2f}'
              f'{"Y" if r.burst else "N":>5}'
              f'{r.th_air:>10.1f}{r.sim_air:>10.1f}{err_old:>8.1f}'
              f'{s["mean"]:>11.1f}{s["sem"]:>8.1f}{err_new:>8.1f}{nsig:>7.1f}s')
        rows.append(dict(variant=r.variant, kem=r.kem, sig=r.sig, link=r.link,
                         loss=r.loss, burst=bool(r.burst), analysis=r.th_air,
                         sim_low=r.sim_air, err_low=err_old, sim_high=s['mean'],
                         sem_high=s['sem'], err_high=err_new, n_sigma=nsig,
                         runs_high=runs))
    out = pd.DataFrame(rows)
    out.to_csv(f'{R}/convergence.csv', index=False)
    print('-' * 100)
    print(f'mean |error| at 40 replications      {out.err_low.abs().mean():6.2f}%')
    print(f'mean |error| at {runs} replications    {out.err_high.abs().mean():6.2f}%')
    print(f'largest deviation, in units of the simulation\'s own standard error: '
          f'{out.n_sigma.max():.1f} sigma')
    print()
    print('written: results/convergence.csv')


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)

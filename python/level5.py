"""level5.py - does the threshold survive at NIST level 5?

The headline threshold was computed for Falcon-512 against ML-DSA-44. The
level-5 pair is Falcon-1024 against ML-DSA-87, and both sides of the ratio in
Theorem 2 move: Falcon's signature advantage widens (its objects grow more
slowly than ML-DSA's) while its signing penalty also widens. Whether the
threshold rises or falls is therefore not obvious from the level-1 result, and
a reviewer will ask.

Reports, for every design and both roles, at levels 1 and 5:
  - the latency threshold of Theorem 2
  - the energy threshold
  - which scheme is admissible under a memory budget

Outputs results/level5_crossover.csv.
"""
import os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R = os.path.join(HERE, '..', 'results')

import theory as TH
import energy as EN

PAIRS = {
    1: ('ML-KEM-512', 'ML-DSA-44', 'Falcon-512'),
    5: ('ML-KEM-1024', 'ML-DSA-87', 'Falcon-1024'),
}
VARIANTS = ('SIG-raw', 'SIG-cert', 'MUT-raw', 'MUT-cert')


def rows_for(hs, level):
    kem, mld, fal = PAIRS[level]
    return hs[hs.kem == kem], mld, fal


def main():
    hs = pd.read_csv(f'{R}/handshake.csv')
    out = []

    print('=' * 104)
    print('A. the threshold at NIST level 1 and level 5')
    print('=' * 104)
    print(f'{"design":<10}{"node":<11}{"level":<7}{"pair":<26}'
          f'{"latency r*":>14}{"energy r*":>14}')
    print('-' * 104)
    for variant in VARIANTS:
        for dev_init in (False, True):
            node = 'initiator' if dev_init else 'responder'
            for level in (1, 5):
                sub, mld, fal = rows_for(hs, level)
                a = sub[(sub.variant == variant) & (sub.sig == mld)]
                b = sub[(sub.variant == variant) & (sub.sig == fal)]
                if a.empty or b.empty:
                    continue
                a, b = a.iloc[0], b.iloc[0]
                c = TH.crossover_rate(a, b, dev_init)
                rl = c['rate_bps'] if c['exists'] else None
                re_ = EN.crossing(a, b, dev_init, energy=True)
                fl = f'{rl/1e3:,.1f} kbit/s' if rl else 'none'
                fe = f'{re_/1e3:,.1f} kbit/s' if re_ else 'none'
                print(f'{variant:<10}{node:<11}{level:<7}'
                      f'{fal+" vs "+mld:<26}{fl:>14}{fe:>14}')
                out.append(dict(variant=variant, node=node, level=level,
                                falcon=fal, mldsa=mld,
                                latency_bps=rl, energy_bps=re_,
                                bits_saved=c['bits_saved'],
                                seconds_paid=c['seconds_paid'],
                                A_mldsa=c['A_a'], A_falcon=c['A_b'],
                                K_mldsa=c['K_a'], K_falcon=c['K_b'],
                                G_mldsa=c['G_a'], G_falcon=c['G_b']))
            print()
    df = pd.DataFrame(out)
    df.to_csv(f'{R}/level5_crossover.csv', index=False)

    print('=' * 104)
    print('B. why it moves: both sides of the ratio grow')
    print('=' * 104)
    for variant in ('SIG-raw', 'MUT-cert'):
        print(f'  {variant}, node as responder:')
        for level in (1, 5):
            g = df[(df.variant == variant) & (df.node == 'responder') &
                   (df.level == level)]
            if g.empty:
                continue
            r = g.iloc[0]
            print(f'    level {level}: Falcon saves {r.bits_saved:>9,.0f} bits, '
                  f'pays {r.seconds_paid*1e3:>8.1f} ms  ->  '
                  f'{(r.latency_bps or 0)/1e3:>8,.1f} kbit/s')
        print()

    print('=' * 104)
    print('C. memory at level 5: the same ordering as level 1, further apart')
    print('=' * 104)
    mf = pd.read_csv(f'{R}/memory_frontier.csv')
    for s in ('Falcon-512', 'ML-DSA-44', 'Falcon-1024', 'ML-DSA-87'):
        g = mf[mf.scheme == s]
        for _, r in g.iterrows():
            print(f'  {s:<14}{r.impl:<11}{r.impl_role:<10}'
                  f'{r.stack_bytes:>9,.0f} B{r.ms:>9.0f} ms')
    print()
    f1024 = mf[(mf.scheme == 'Falcon-1024') & (mf.impl == 'm4f')].iloc[0]
    m87f = mf[(mf.scheme == 'ML-DSA-87') & (mf.impl == 'm4f')].iloc[0]
    m87s = mf[(mf.scheme == 'ML-DSA-87') & (mf.impl == 'm4fstack')].iloc[0]
    m44f = mf[(mf.scheme == 'ML-DSA-44') & (mf.impl == 'm4f')].iloc[0]
    f512 = mf[(mf.scheme == 'Falcon-512') & (mf.impl == 'm4f')].iloc[0]
    print(f'  The speed-optimised ML-DSA needs more signing stack than Falcon at')
    print(f'  BOTH levels, and the gap widens: '
          f'{m44f.stack_bytes/f512.stack_bytes:.2f}x at level 1, '
          f'{m87f.stack_bytes/f1024.stack_bytes:.2f}x at level 5.')
    print(f'    Falcon-1024 (m4f)      {f1024.stack_bytes:>9,.0f} B  '
          f'{f1024.ms:>7.0f} ms')
    print(f'    ML-DSA-87   (m4f)      {m87f.stack_bytes:>9,.0f} B  '
          f'{m87f.ms:>7.0f} ms   '
          f'{m87f.stack_bytes/f1024.stack_bytes:.2f}x Falcon\'s stack')
    print(f'    ML-DSA-87   (m4fstack) {m87s.stack_bytes:>9,.0f} B  '
          f'{m87s.ms:>7.0f} ms   '
          f'{f1024.stack_bytes/m87s.stack_bytes:.1f}x LESS than Falcon')
    print()
    print('  So the level-5 conclusion is the level-1 one, sharper: the only way')
    print('  to sign at level 5 inside a small budget is the stack-optimised')
    print('  ML-DSA, and it is the slower of the two implementations but still')
    print(f'  {f1024.cycles_mean/m87s.cycles_mean:.2f}x faster than Falcon-1024.')
    print()
    print('written: results/level5_crossover.csv')


if __name__ == '__main__':
    main()

"""memory_analysis.py - what a memory budget actually permits, by implementation.

Selection over schemes alone is the wrong frame. pqm4 ships a stack-optimised
implementation of ML-DSA and of ML-KEM, and for ML-DSA the difference is large
enough to change which schemes are admissible at all. Falcon has no such
variant. So the admissible set is a set of (scheme, implementation) pairs, and
the rate analysis of Theorem 2 only ranks what is left after memory prunes.

Outputs results/memory_frontier.csv and results/impl_crossover.csv.
"""
import os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R = os.path.join(HERE, '..', 'results')

import theory as TH

DEV_HZ = 64e6


def variants():
    return pd.read_csv(f'{R}/pqm4_variants.csv')


def signing_frontier():
    """For each signature scheme, the stack/speed options available for signing."""
    v = variants()
    s = v[(v.op == 'sign') & v.stack_bytes.notna()].copy()
    s['ms'] = s.cycles_mean / DEV_HZ * 1e3
    s['kb'] = s.stack_bytes / 1024
    return s[['scheme', 'impl', 'impl_role', 'cycles_mean', 'ms',
              'stack_bytes', 'kb']].sort_values(['scheme', 'stack_bytes'])


def best_under(budget_bytes, buffer_bytes):
    """Cheapest signing option whose stack fits in what the buffer leaves."""
    s = signing_frontier()
    room = budget_bytes - buffer_bytes
    ok = s[s.stack_bytes <= room]
    if ok.empty:
        return None, room
    return ok.loc[ok.cycles_mean.idxmin()], room


def main():
    pd.set_option('display.width', 200)
    s = signing_frontier()

    print('=' * 92)
    print('A. signing options, by implementation')
    print('=' * 92)
    print(f'{"scheme":<18}{"impl":<11}{"role":<10}{"stack":>9}{"sign":>10}'
          f'{"penalty vs fastest":>20}')
    print('-' * 92)
    for sch, g in s.groupby('scheme', sort=False):
        fastest = g.cycles_mean.min()
        for _, r in g.iterrows():
            pen = '' if r.cycles_mean == fastest else f'{r.cycles_mean/fastest:.2f}x'
            print(f'{r.scheme:<18}{r.impl:<11}{r.impl_role:<10}'
                  f'{r.stack_bytes:>9,.0f}{r.ms:>9.0f}ms{pen:>20}')
    s.to_csv(f'{R}/memory_frontier.csv', index=False)

    print()
    print('=' * 92)
    print('B. what each budget admits for a SIGNING node')
    print('=' * 92)
    hs = pd.read_csv(f'{R}/handshake.csv')
    l1 = hs[hs.kem == 'ML-KEM-512']
    buf = int(l1[(l1.variant == 'SIG-raw') & (l1.sig == 'ML-DSA-44')]
              [['msg1', 'msg2', 'msg3']].max(axis=1).iloc[0])
    print(f'  largest flight to buffer (SIG-raw, level 1): {buf:,} bytes')
    print()
    print(f'{"budget":>9}{"room for stack":>16}   admissible signing options')
    print('-' * 92)
    rows = []
    for kb in (8, 16, 24, 32, 48, 64, 128):
        room = kb * 1024 - buf
        ok = s[s.stack_bytes <= room]
        names = ', '.join(f'{r.scheme} ({r.impl})'
                          for _, r in ok.sort_values('cycles_mean').iterrows()) or 'none'
        print(f'{kb:>7} kB{room:>15,}   {names}')
        best, _ = best_under(kb * 1024, buf)
        rows.append(dict(budget_kb=kb, room=room, n_options=len(ok),
                         best=f'{best.scheme} ({best.impl})' if best is not None else None,
                         best_ms=float(best.ms) if best is not None else None))
    pd.DataFrame(rows).to_csv(f'{R}/memory_admissible.csv', index=False)

    print()
    print('=' * 92)
    print('C. the comparison a constrained node is actually making')
    print('=' * 92)
    f512 = s[(s.scheme == 'Falcon-512') & (s.impl == 'm4f')].iloc[0]
    m44s = s[(s.scheme == 'ML-DSA-44') & (s.impl == 'm4fstack')].iloc[0]
    m44f = s[(s.scheme == 'ML-DSA-44') & (s.impl == 'm4f')].iloc[0]
    print(f'  Falcon-512       {f512.stack_bytes:>8,.0f} B stack   {f512.ms:>7.0f} ms   '
          f'no stack-optimised variant exists')
    print(f'  ML-DSA-44 m4f    {m44f.stack_bytes:>8,.0f} B stack   {m44f.ms:>7.0f} ms')
    print(f'  ML-DSA-44 stack  {m44s.stack_bytes:>8,.0f} B stack   {m44s.ms:>7.0f} ms   '
          f'{m44s.cycles_mean/m44f.cycles_mean:.2f}x slower than m4f')
    print()
    print(f'  stack saved by the ML-DSA variant      '
          f'{m44f.stack_bytes - m44s.stack_bytes:>9,.0f} B '
          f'({m44f.stack_bytes/m44s.stack_bytes:.1f}x)')
    print(f'  ML-DSA-44 (stack) against Falcon-512   '
          f'{f512.cycles_mean/m44s.cycles_mean:>9.2f}x faster to sign, '
          f'{f512.stack_bytes/m44s.stack_bytes:.1f}x less stack')
    print()
    print('  So on a node that cannot afford Falcon\'s signing stack, the scheme that')
    print('  replaces it is faster as well as smaller in memory. Theorem 2 ranks only')
    print('  what memory leaves admissible, and here it leaves Falcon out entirely.')

    # ---- how the threshold moves with the implementation
    print()
    print('=' * 92)
    print('D. the threshold depends on the implementation, not just the scheme')
    print('=' * 92)
    import device_model as DM
    rows = []
    orig = DM._m4
    for impl, cyc in (('m4f', m44f.cycles_mean), ('m4fstack', m44s.cycles_mean)):
        DM._load()
        DM._m4[('ML-DSA-44', 'sign')] = float(cyc)
        a = l1[(l1.variant == 'SIG-raw') & (l1.sig == 'ML-DSA-44')].iloc[0]
        b = l1[(l1.variant == 'SIG-raw') & (l1.sig == 'Falcon-512')].iloc[0]
        c = TH.crossover_rate(a, b, False)
        rows.append(dict(impl=impl, mldsa_sign_cycles=cyc,
                         exists=c['exists'], rate_bps=c['rate_bps'],
                         seconds_paid=c['seconds_paid']))
        print(f'  ML-DSA-44 {impl:<9} sign {cyc/1e6:>6.2f} Mcyc   '
              f'r* = {c["rate_bps"]/1e3:>8,.1f} kbit/s   '
              f'(Falcon pays {c["seconds_paid"]*1e3:>7.1f} ms)')
    DM._m4[('ML-DSA-44', 'sign')] = float(m44f.cycles_mean)   # restore
    pd.DataFrame(rows).to_csv(f'{R}/impl_crossover.csv', index=False)
    print()
    print('  The threshold is a property of the measured pair, so it moves when the')
    print('  implementation does. Reporting one number per scheme pair is not enough.')
    print()
    print('written: results/memory_frontier.csv, memory_admissible.csv, impl_crossover.csv')


if __name__ == '__main__':
    main()

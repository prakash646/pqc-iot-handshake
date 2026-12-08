"""select_scheme.py - choose a KEM and signature scheme for a given deployment.

What a deployer actually chooses is narrower than it first appears. The
authentication model is given to them by the application: whether the node must
authenticate the peer, whether the peer must authenticate the node, and whether
certificates travel on the wire or keys are provisioned. That fixes the handshake
variant. What is left to choose is the parameter pair inside it, and that is
where the link rate and the node's role decide the answer.

Two inputs make this a real constraint rather than a ranking exercise.

RAM. A node must buffer the largest flight it handles, because reassembly of a
fragmented transcript is not incremental, and it must have stack for whichever
primitive it is running. Primitives run one at a time, so the requirement is the
MAXIMUM over the operations that side performs, not their sum, and it depends on
the side: ML-DSA-44 needs 44,816 bytes to sign but 8,912 to verify, and
Falcon-512 needs 41,952 to sign but 2,976 to verify. The operations each side
performs come from the composition matrix, so the RAM figure is role-aware for
the same reason the latency figure is. Stack figures are pqm4's, measured on the
device; the prototype's own x86 high-water marks are not a usable proxy.

Rate. Cost is affine in the reciprocal of the PHY rate, so each candidate costs
one expression to evaluate and the ordering between any two changes at most once
-- at the crossover rate of theory.crossover_rate.

Outputs results/selection.csv and results/decision_regions.csv.
"""
import csv, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R = os.path.join(HERE, '..', 'results')

import theory as TH
from op_composition import COMP, OPS

# NIST category of each parameter set, as published
LEVEL = {
    'ML-KEM-512': 1, 'ML-KEM-768': 3, 'ML-KEM-1024': 5, 'HQC-128': 1,
    'ML-DSA-44': 2, 'ML-DSA-65': 3, 'ML-DSA-87': 5,
    'Falcon-512': 1, 'Falcon-padded-512': 1, 'Falcon-1024': 5,
    'SPHINCS+-128f': 1, 'SPHINCS+-128s': 1, '-': 0,
}

# which (scheme slot, pqm4 op) each composition count refers to
OP_SLOT = {
    'kem_keygen': ('kem', 'keygen'), 'kem_enc': ('kem', 'encaps'),
    'kem_dec': ('kem', 'decaps'), 'sig_sign': ('sig', 'sign'),
    'sig_verify': ('sig', 'verify'),
}


def stack_table(impl_pref='speed'):
    """{(scheme, op): bytes} measured on the Cortex-M4 by pqm4.

    One implementation per scheme. impl_pref chooses which: 'speed' takes the
    fastest available, 'stack' prefers the stack-optimised variant where pqm4
    ships one. Selection proper should range over both; see variant_table.
    """
    best = {}
    for r in csv.DictReader(open(f'{R}/pqm4_variants.csv')):
        if not r['stack_bytes']:
            continue
        k, role = (r['scheme'], r['op']), r['impl_role']
        cur = best.get(k)
        if cur is None or (role == impl_pref and cur[1] != impl_pref):
            best[k] = (int(r['stack_bytes']), role)
    return {k: v[0] for k, v in best.items()}


def variant_table():
    """{(scheme, impl): {op: (stack_bytes, cycles, role)}} -- every pqm4 variant.

    This is what Algorithm 3 ranges over. Falcon has only speed-optimised and
    portable implementations; ML-KEM and ML-DSA also have stack-optimised ones,
    and for ML-DSA signing that difference decides admissibility on a small node.
    """
    out = {}
    for r in csv.DictReader(open(f'{R}/pqm4_variants.csv')):
        if not r['stack_bytes']:
            continue
        out.setdefault((r['scheme'], r['impl']), {})[r['op']] = (
            int(r['stack_bytes']), float(r['cycles_mean']), r['impl_role'])
    return out


def peak_stack(variant, kem, sig, side, stack):
    """Largest single-primitive stack this side needs, with the operation.

    Primitives are invoked sequentially, so the handshake's stack high-water
    mark is the maximum over the operations the side performs rather than their
    sum. Returns (bytes, name of the driving operation).
    """
    counts = COMP[variant][0 if side == 'initiator' else 1]
    best, which = 0, None
    for op, n in zip(OPS, counts):
        if not n:
            continue
        slot, pq = OP_SLOT[op]
        scheme = kem if slot == 'kem' else sig
        if not scheme or scheme == '-':
            continue
        b = stack.get((scheme, pq), 0)
        if b > best:
            best, which = b, f'{scheme} {pq}'
    return best, which


def ram_required(row, side, stack):
    """(total, buffer, stack, driving op) for one side of one handshake."""
    flights = TH.flights_of(row)
    buf = max(flights) if flights else 0
    stk, which = peak_stack(row.variant, row.kem, row.sig, side, stack)
    return buf + stk, buf, stk, which


def candidates(stack=None):
    stack = stack if stack is not None else stack_table()
    hs = pd.read_csv(f'{R}/handshake.csv')
    out = []
    for _, r in hs.iterrows():
        lvl = min([LEVEL.get(x, 0) for x in (r.kem, r.sig) if x and x != '-'] or [0])
        for side in ('initiator', 'responder'):
            ram, buf, stk, which = ram_required(r, side, stack)
            out.append(dict(row=r, variant=r.variant, kem=r.kem, sig=r.sig,
                            side=side, level=lvl, ram=ram, buffer=buf,
                            stack=stk, driver=which))
    return out


def select(variant, rate_bps, side, min_level, ram_budget, cands=None):
    """Cheapest feasible parameter pair within one authentication model.

    O(|C|) in the number of candidate pairs: the on-air bytes and frame count of
    each design are properties of the design, not the deployment, so they are
    computed once; each evaluation at a given rate is then a fixed number of
    arithmetic operations.
    """
    cands = cands if cands is not None else candidates()
    dev_init = side == 'initiator'
    feasible = []
    for c in cands:
        if c['variant'] != variant or c['side'] != side:
            continue
        if c['level'] < min_level or c['ram'] > ram_budget:
            continue
        feasible.append((TH.latency_at(c['row'], dev_init, rate_bps), c))
    if not feasible:
        return None
    feasible.sort(key=lambda x: x[0])
    best_t, best = feasible[0]
    margin = None
    if len(feasible) > 1:
        second_t, second = feasible[1]
        margin = dict(runner_up=f"{second['kem']}+{second['sig']}",
                      gap_pct=(second_t - best_t) / best_t * 100)
        cr = TH.crossover_rate(second['row'], best['row'], dev_init)
        if cr['exists']:
            margin['switch_at_bps'] = cr['rate_bps']
    return dict(kem=best['kem'], sig=best['sig'], latency_s=best_t,
                ram=best['ram'], buffer=best['buffer'], stack=best['stack'],
                driver=best['driver'], level=best['level'],
                n_feasible=len(feasible), margin=margin)


def main():
    stack = stack_table()
    cands = candidates(stack)

    print('=' * 108)
    print('A. RAM depends on the role, because stack depends on the operation')
    print('=' * 108)
    print(f'{"scheme":<18}{"sign":>10}{"verify":>10}{"ratio":>8}   '
          f'{"keygen":>10}')
    print('-' * 108)
    for s in ('ML-DSA-44', 'ML-DSA-65', 'ML-DSA-87', 'Falcon-512', 'Falcon-1024',
              'SPHINCS+-128f', 'SPHINCS+-128s'):
        sg, vf = stack.get((s, 'sign'), 0), stack.get((s, 'verify'), 0)
        kg = stack.get((s, 'keygen'), 0)
        print(f'{s:<18}{sg:>10,}{vf:>10,}{sg/vf:>7.1f}x{kg:>11,}')

    print()
    print('=' * 108)
    print('B. selected parameter pair, within each authentication model')
    print('=' * 108)
    rates = [(0.25e3, 'LoRa SF12'), (5.5e3, 'LoRa SF7'), (250e3, '802.15.4'),
             (1e6, 'BLE 1M')]
    rams = [(32 * 1024, '32 kB'), (64 * 1024, '64 kB')]
    rows = []
    for variant in ('KEM-raw', 'SIG-raw', 'SIG-cert', 'MUT-raw', 'MUT-cert'):
        print()
        print(f'  {variant}')
        print(f'    {"rate":<12}{"RAM":<7}{"node":<11}{"lvl":<5}'
              f'{"chosen":<30}{"latency":>10}{"RAM used":>10}  limited by')
        print('    ' + '-' * 96)
        for rate, rname in rates:
            for ram, ramname in rams:
                for side in ('initiator', 'responder'):
                    for lvl in (1,):
                        s = select(variant, rate, side, lvl, ram, cands=cands)
                        if s is None:
                            print(f'    {rname:<12}{ramname:<7}{side:<11}{lvl:<5}'
                                  f'{"-- nothing fits --":<30}')
                            rows.append(dict(variant=variant, rate_bps=rate,
                                             rate_name=rname, ram_budget=ram,
                                             side=side, level=lvl, feasible=0))
                            continue
                        lat = (f"{s['latency_s']*1e3:,.0f} ms" if s['latency_s'] < 10
                               else f"{s['latency_s']:,.1f} s")
                        print(f'    {rname:<12}{ramname:<7}{side:<11}{lvl:<5}'
                              f'{s["kem"]+"+"+s["sig"]:<30}{lat:>10}'
                              f'{s["ram"]/1024:>8.1f} kB  {s["driver"] or "-"}')
                        rows.append(dict(variant=variant, rate_bps=rate,
                                         rate_name=rname, ram_budget=ram,
                                         side=side, level=lvl,
                                         feasible=s['n_feasible'], kem=s['kem'],
                                         sig=s['sig'], latency_s=s['latency_s'],
                                         ram_used=s['ram'], buffer=s['buffer'],
                                         stack=s['stack'], driver=s['driver'],
                                         runner_up=(s['margin'] or {}).get('runner_up'),
                                         gap_pct=(s['margin'] or {}).get('gap_pct'),
                                         switch_at_bps=(s['margin'] or {}).get('switch_at_bps')))
    pd.DataFrame(rows).to_csv(f'{R}/selection.csv', index=False)

    print()
    print('=' * 108)
    print('C. decision regions: which signature wins, as the rate varies')
    print('=' * 108)
    hs = pd.read_csv(f'{R}/handshake.csv')
    hs = hs[hs.kem == 'ML-KEM-512']
    reg = []
    for variant in ('SIG-raw', 'SIG-cert', 'MUT-raw', 'MUT-cert'):
        for side in ('initiator', 'responder'):
            dev_init = side == 'initiator'
            a = hs[(hs.variant == variant) & (hs.sig == 'ML-DSA-44')]
            b = hs[(hs.variant == variant) & (hs.sig == 'Falcon-512')]
            if a.empty or b.empty:
                continue
            c = TH.crossover_rate(a.iloc[0], b.iloc[0], dev_init)
            lo = 'Falcon-512' if TH.latency_at(b.iloc[0], dev_init, 1e2) < \
                                 TH.latency_at(a.iloc[0], dev_init, 1e2) else 'ML-DSA-44'
            hi = 'Falcon-512' if TH.latency_at(b.iloc[0], dev_init, 1e9) < \
                                 TH.latency_at(a.iloc[0], dev_init, 1e9) else 'ML-DSA-44'
            reg.append(dict(variant=variant, side=side,
                            crossover_bps=c['rate_bps'] if c['exists'] else np.nan,
                            exists=c['exists'], below=lo, above=hi,
                            bits_saved=c['bits_saved'], seconds_paid=c['seconds_paid']))
            r = f"{c['rate_bps']/1e3:,.1f} kbps" if c['exists'] else 'none'
            print(f'  {variant:<10}{side:<11}{r:>14}   '
                  f'{lo} below / {hi} above' if c['exists']
                  else f'  {variant:<10}{side:<11}{r:>14}   {hi} at every rate')
    pd.DataFrame(reg).to_csv(f'{R}/decision_regions.csv', index=False)
    print()
    print('written: results/selection.csv, results/decision_regions.csv')


if __name__ == '__main__':
    main()

"""Speed and stack of every pqm4 implementation variant of our parameter sets.

The earlier extraction took one implementation per scheme -- the fastest one --
and that silently discarded the choice a memory-constrained deployment actually
has. pqm4 ships stack-optimised implementations (m4fstack) of ML-KEM and ML-DSA
alongside the speed-optimised ones, and they are not a marginal difference:
ML-DSA-44 signs in 5,080 bytes of stack instead of 44,816, at just over three
times the cycle count. Falcon has no such variant, so a node that cannot afford
41,952 bytes of signing stack cannot run Falcon at all, whatever the link rate
analysis says it should prefer.

This writes one row per (scheme, implementation, operation) with both the cycle
count and the stack figure, so selection can range over implementations as well
as schemes.

Source: github.com/mupq/pqm4 benchmarks.csv
Output: results/pqm4_variants.csv
"""
import csv, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pqm4_map import KEM_MAP, SIG_MAP, PQM4

KEM_OPS = ['keygen', 'encaps', 'decaps']
SIG_OPS = ['keygen', 'sign', 'verify']

# which implementations we are willing to consider, in preference order
KEM_IMPLS = ['m4fspeed', 'm4fstack', 'clean']
SIG_IMPLS = ['m4f', 'm4fstack', 'ref', 'clean']

ROLE = {'m4fspeed': 'speed', 'm4f': 'speed', 'm4fstack': 'stack',
        'clean': 'portable', 'ref': 'portable'}


def _rows():
    with open(PQM4, newline='') as f:
        return list(csv.reader(f))


def load_speed(rows):
    out = {}

    def take(lo, hi, ops):
        for r in rows[lo:hi]:
            if not r or not r[0].strip() or r[0].startswith('Scheme'):
                continue
            try:
                v = [int(x) for x in r[2:11]]
            except ValueError:
                continue
            key = (r[0].split(' (')[0].strip(), r[1].strip())
            out[key] = {op: (v[3 * i], v[3 * i + 1], v[3 * i + 2])
                        for i, op in enumerate(ops)}
    take(3, 19, KEM_OPS)
    take(21, 146, SIG_OPS)
    return out


def load_memory(rows):
    start = next(i for i, r in enumerate(rows) if r and r[0].strip() == 'Memory Evaluation')
    end = next(i for i, r in enumerate(rows[start + 1:], start + 1)
               if r and r[0].strip().endswith('Evaluation'))
    out = {}
    ops = KEM_OPS
    for r in rows[start:end]:
        if not r or not r[0].strip():
            continue
        if r[0].strip() == 'Scheme':
            ops = KEM_OPS if 'Encapsulation' in r[3] else SIG_OPS
            continue
        try:
            v = [int(x) for x in r[2:5]]
        except ValueError:
            continue
        key = (r[0].split(' (')[0].strip(), r[1].strip())
        out.setdefault(key, {}).update(dict(zip(ops, v)))
    return out


def main():
    rows = _rows()
    speed, mem = load_speed(rows), load_memory(rows)
    w = csv.writer(sys.stdout)
    w.writerow(['scheme', 'impl', 'impl_role', 'op', 'pqm4_row',
                'cycles_mean', 'cycles_min', 'cycles_max', 'stack_bytes', 'note'])
    for ours, (row, _p, _f, note) in list(KEM_MAP.items()) + list(SIG_MAP.items()):
        is_kem = ours in KEM_MAP
        ops = KEM_OPS if is_kem else SIG_OPS
        for impl in (KEM_IMPLS if is_kem else SIG_IMPLS):
            if (row, impl) not in speed:
                continue
            for op in ops:
                if op not in speed[(row, impl)]:
                    continue
                mn, lo, hi = speed[(row, impl)][op]
                st = mem.get((row, impl), {}).get(op, '')
                w.writerow([ours, impl, ROLE.get(impl, impl), op, row,
                            mn, lo, hi, st, note])


if __name__ == '__main__':
    main()

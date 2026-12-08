"""Map the paper's 12 parameter sets onto measured pqm4 Cortex-M4 cycle counts.

Replaces the single global kappa with per-scheme, per-operation measured cycles.
Source: github.com/mupq/pqm4 benchmarks.csv
"""
import csv, sys, os

PQM4 = os.path.join(os.path.dirname(__file__), '..', '..', 'pqm4_data', 'benchmarks.csv')

# our scheme name -> (pqm4 row name, preferred impl, fallback impl, note)
KEM_MAP = {
    'ML-KEM-512':  ('ml-kem-512',  'm4fspeed', 'clean', ''),
    'ML-KEM-768':  ('ml-kem-768',  'm4fspeed', 'clean', ''),
    'ML-KEM-1024': ('ml-kem-1024', 'm4fspeed', 'clean', ''),
    'HQC-128':     ('hqc-128',     'clean',    'clean', 'no optimised M4 implementation in pqm4'),
}
SIG_MAP = {
    'ML-DSA-44':         ('ml-dsa-44',              'm4f', 'clean', ''),
    'ML-DSA-65':         ('ml-dsa-65',              'm4f', 'clean', ''),
    'ML-DSA-87':         ('ml-dsa-87',              'm4f', 'clean', ''),
    'Falcon-512':        ('fndsa_provisional-512',  'm4f', 'ref',   'FIPS 206 draft name FN-DSA'),
    'Falcon-padded-512': ('fndsa_provisional-512',  'm4f', 'ref',   'padded variant absent from pqm4; '
                                                                    'identical core cost, differs only in signature encoding'),
    'Falcon-1024':       ('fndsa_provisional-1024', 'm4f', 'ref',   'FIPS 206 draft name FN-DSA'),
    'SPHINCS+-128f':     ('sphincs-sha2-128f-simple', 'clean', 'clean', 'no optimised M4 implementation in pqm4'),
    'SPHINCS+-128s':     ('sphincs-sha2-128s-simple', 'clean', 'clean', 'no optimised M4 implementation in pqm4'),
}

def load_speed(path):
    """Return {(scheme_row, impl): {op: (mean, min, max)}} for both speed sections."""
    out = {}
    with open(path, newline='') as f:
        rows = list(csv.reader(f))
    # section boundaries: KEM speed rows 3..19 (0-based 3..18), SIG speed 21..146
    def take(lo, hi, ops):
        for r in rows[lo:hi]:
            if not r or not r[0].strip() or r[0].startswith('Scheme'):
                continue
            name = r[0].split(' (')[0].strip()
            impl = r[1].strip()
            try:
                vals = [int(x) for x in r[2:11]]
            except ValueError:
                continue
            d = {}
            for i, op in enumerate(ops):
                d[op] = (vals[3*i], vals[3*i+1], vals[3*i+2])   # mean, min, max
            out[(name, impl)] = d
    take(3, 19, ['keygen', 'encaps', 'decaps'])
    take(21, 146, ['keygen', 'sign', 'verify'])
    return out

def main():
    speed = load_speed(PQM4)
    w = csv.writer(sys.stdout)
    w.writerow(['scheme', 'op', 'pqm4_row', 'impl', 'cycles_mean', 'cycles_min', 'cycles_max', 'note'])
    for ours, (row, pref, fb, note) in list(KEM_MAP.items()) + list(SIG_MAP.items()):
        ops = ['keygen', 'encaps', 'decaps'] if ours in KEM_MAP else ['keygen', 'sign', 'verify']
        impl = pref if (row, pref) in speed else fb
        if (row, impl) not in speed:
            print(f'MISSING {ours} -> {row}/{impl}', file=sys.stderr)
            continue
        for op in ops:
            mean, mn, mx = speed[(row, impl)][op]
            w.writerow([ours, op, row, impl, mean, mn, mx, note])

if __name__ == '__main__':
    main()

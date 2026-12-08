"""Map the paper's 12 parameter sets onto measured pqm4 Cortex-M4 stack usage.

The prototype's own stack high-water marks are x86 figures and are not a proxy
for the device: the host compiler's frame layout and the absence of any RAM
pressure make them far larger than what the same primitive needs on a
Cortex-M4. pqm4 reports stack usage measured on the device, in its "Memory
Evaluation" section, so the RAM feasibility test uses those instead.

Scheme-to-row mapping is shared with pqm4_map.py so the stack and cycle figures
always come from the same implementation.

Source: github.com/mupq/pqm4 benchmarks.csv
Output: results/pqm4_stack.csv
"""
import csv, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pqm4_map import KEM_MAP, SIG_MAP, PQM4


def load_memory(path):
    """{(scheme_row, impl): {op: bytes}} from the Memory Evaluation section."""
    with open(path, newline='') as f:
        rows = list(csv.reader(f))
    # locate the section and its two sub-tables by their headers
    start = next(i for i, r in enumerate(rows) if r and r[0].strip() == 'Memory Evaluation')
    end = next(i for i, r in enumerate(rows[start + 1:], start + 1)
               if r and r[0].strip().endswith('Evaluation'))
    heads = [i for i, r in enumerate(rows[start:end], start)
             if r and r[0].strip() == 'Scheme']
    out = {}
    for h in heads:
        ops = (['keygen', 'encaps', 'decaps'] if 'Encapsulation' in rows[h][3]
               else ['keygen', 'sign', 'verify'])
        for r in rows[h + 1:end]:
            if not r or not r[0].strip() or r[0].strip() == 'Scheme':
                if r and r[0].strip() == 'Scheme':
                    break
                continue
            name = r[0].split(' (')[0].strip()
            impl = r[1].strip()
            try:
                vals = [int(x) for x in r[2:5]]
            except ValueError:
                continue
            out.setdefault((name, impl), {}).update(dict(zip(ops, vals)))
    return out


def main():
    mem = load_memory(PQM4)
    w = csv.writer(sys.stdout)
    w.writerow(['scheme', 'op', 'pqm4_row', 'impl', 'stack_bytes', 'note'])
    for ours, (row, pref, fb, note) in list(KEM_MAP.items()) + list(SIG_MAP.items()):
        ops = ['keygen', 'encaps', 'decaps'] if ours in KEM_MAP else ['keygen', 'sign', 'verify']
        impl = pref if (row, pref) in mem else fb
        if (row, impl) not in mem:
            print(f'MISSING {ours} -> {row}/{impl}', file=sys.stderr)
            continue
        for op in ops:
            if op in mem[(row, impl)]:
                w.writerow([ours, op, row, impl, mem[(row, impl)][op], note])


if __name__ == '__main__':
    main()

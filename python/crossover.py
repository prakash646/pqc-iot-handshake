"""At what link rate does the cheaper signature scheme change?

The comparison between Falcon-512 and ML-DSA-44 is not a property of the
algorithms alone. Falcon's objects are smaller, so it wins when airtime
dominates; ML-DSA signs 5.7x faster on a Cortex-M4, so it wins when compute
dominates. Somewhere between LoRaWAN and BLE the two effects balance.

This sweeps the PHY rate of an IEEE 802.15.4-style link while leaving the MAC
framing, CSMA, acknowledgement and turnaround costs untouched, so the only
thing that varies is how long a byte takes to put on the air. For each design
and each role of the constrained node it reports the rate at which the two
schemes cost the same.

Output: results/crossover.csv
"""
import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import link_model as LM

R = os.path.join(HERE, '..', 'results')
BASE_RATE = 250e3          # IEEE 802.15.4 O-QPSK at 2.4 GHz
BASE_PER_BYTE = 32e-6      # 8 bits / 250 kbps
FIXED = 1.12e-3 + 0.128e-3 + 0.736e-3    # CSMA + ACK + turnaround, per frame


def scaled_link(mult):
    """802.15.4 with the PHY rate multiplied by `mult`; MAC overheads unchanged."""
    per_byte = BASE_PER_BYTE / mult
    return dict(frames=LM.frames_154,
                t=lambda onair, pb=per_byte: onair * pb + FIXED,
                link_retries=3, app_timeout=2.0, app_retx=4, duty=None, per_event=None)


SWEPT = '__swept__'


def cost(row, device_is_initiator, link, runs=200, seed=0):
    LM.LINKS[SWEPT] = link          # handshake() looks the link up by name
    LM.rng = np.random.default_rng(seed)
    out = []
    for _ in range(runs):
        fl, comp = LM.per_flight_compute(row, device_is_initiator, None, 0)
        ok, t, _air = LM.handshake(SWEPT, fl, comp, LM.Chan(0.0, False), False)
        if ok:
            out.append(t)
    return float(np.median(out)) if out else float('nan')


def main():
    hs = pd.read_csv(f'{R}/handshake.csv')
    hs = hs[hs.kem == 'ML-KEM-512']
    mults = np.logspace(-3, 2.5, 34)          # 250 bps .. 79 Mbps
    rows = []
    for variant in ('SIG-raw', 'SIG-cert', 'MUT-raw', 'MUT-cert'):
        for dev_init in (True, False):
            r_f = hs[(hs.variant == variant) & (hs.sig == 'Falcon-512')]
            r_m = hs[(hs.variant == variant) & (hs.sig == 'ML-DSA-44')]
            if r_f.empty or r_m.empty:
                continue
            r_f, r_m = r_f.iloc[0], r_m.iloc[0]
            for mult in mults:
                link = scaled_link(mult)
                tf = cost(r_f, dev_init, link, seed=11)
                tm = cost(r_m, dev_init, link, seed=11)
                rows.append(dict(variant=variant,
                                 device='initiator' if dev_init else 'responder',
                                 rate_bps=BASE_RATE * mult,
                                 falcon_s=tf, mldsa_s=tm,
                                 ratio=tf / tm if tm else float('nan')))
    df = pd.DataFrame(rows)
    df.to_csv(f'{R}/crossover.csv', index=False)

    # locate the crossing by linear interpolation in log(rate) of log(ratio)
    print(f"{'variant':<11}{'node':<11}{'crossover rate':>17}  cheaper below / above")
    print('-' * 70)
    for (v, d), g in df.groupby(['variant', 'device']):
        g = g.sort_values('rate_bps')
        lr, lq = np.log10(g.rate_bps.values), np.log10(g.ratio.values)
        sign = np.sign(lq)
        idx = np.where(np.diff(sign) != 0)[0]
        if len(idx) == 0:
            who = 'Falcon' if lq[-1] < 0 else 'ML-DSA'
            print(f'{v:<11}{d:<11}{"none in range":>17}  {who} everywhere')
            continue
        i = idx[0]
        x = lr[i] + (0 - lq[i]) * (lr[i + 1] - lr[i]) / (lq[i + 1] - lq[i])
        rate = 10 ** x
        lo = 'Falcon' if lq[0] < 0 else 'ML-DSA'
        hi = 'Falcon' if lq[-1] < 0 else 'ML-DSA'
        unit = f'{rate/1e3:,.1f} kbps' if rate < 1e6 else f'{rate/1e6:,.2f} Mbps'
        print(f'{v:<11}{d:<11}{unit:>17}  {lo} below, {hi} above')


if __name__ == '__main__':
    main()

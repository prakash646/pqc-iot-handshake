"""energy.py - energy per handshake, from measured cycles and exact airtime.

Nothing here needs hardware. The two terms are already in hand: Theorem 1 gives
the exact expected airtime of every flight, including retransmissions, and the
device cost model gives measured cycle counts. Multiplying each by a datasheet
current turns a time budget into an energy budget.

    E = (cycles / f) * I_cpu * V          compute
      + t_tx * I_tx * V                   transmitting its own flights
      + t_rx * I_rx * V                   receiving the peer's

The split matters because the three currents differ, and differ by much more on
a sub-GHz radio than on a 2.4 GHz one. That gives the energy problem the same
affine structure as the latency problem, with a different crossover.

Currents are datasheet typicals at a single stated operating point, not
instrumented measurements. They are modelled on exactly the same footing as the
pqm4 cycle counts, and the paper says so.

Sources
  nRF52840 Product Specification v1.5, section 5.2 "Current consumption".
    Cortex-M4F at 64 MHz with an integrated BLE and IEEE 802.15.4 radio, so one
    part covers two of the three links at the clock the paper already assumes.
    All rows below are the DC/DC regulator entries; the LDO entries are roughly
    1.6x larger and the front-page "4.8 mA TX / 4.6 mA RX" figures are neither.
  Semtech SX1261/2 Data Sheet Rev 2.1, tables 3-5 and 3-6.

Output: results/energy.csv
"""
import os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R = os.path.join(HERE, '..', 'results')

import link_theory as LT
import theory as TH

V = 3.0                 # supply, volts; the DC/DC reference point
F_CPU = 64e6            # Hz, matches the device model

# nRF52840 v1.5 section 5.2, DC/DC regulator
I_CPU = 3.3e-3          # ICPU0, CoreMark @64 MHz from flash, HFXO
RADIO = {
    # link            I_tx       I_rx      source
    '802.15.4': (6.40e-3, 6.53e-3, 'nRF52840 IRADIO_TX5 / IRADIO_RX2'),
    'BLE-4.2+': (6.40e-3, 6.26e-3, 'nRF52840 IRADIO_TX1 / IRADIO_RX0'),
    # SX1262 at +14 dBm EU868 with the optimal PA setting; the generic
    # +14 dBm row is 90 mA, which we report as a sensitivity case.
    'LoRa-SF7': (45.0e-3, 4.2e-3, 'SX1262 IDDTX +14 dBm optimal / IDDRX DC-DC'),
    'LoRa-SF12': (45.0e-3, 4.2e-3, 'SX1262 IDDTX +14 dBm optimal / IDDRX DC-DC'),
}
I_TX_LORA_GENERIC = 90.0e-3     # SX1262 +14 dBm without the optimal PA setting

# Cells. Capacity in Ah; max_pulse is the current the chemistry can actually
# deliver, which is the part a datasheet-only energy budget usually forgets.
CELLS = {
    'CR2032 coin': dict(mah=225, v=3.0, max_pulse=15e-3,
                        note='coin cell, high internal resistance'),
    '2x AA alkaline': dict(mah=2000, v=3.0, max_pulse=500e-3,
                           note='conservative capacity at a low duty cycle'),
}


def flight_direction(n_flights, device_is_initiator):
    """True where the device is the sender of that flight.

    Flights alternate, the initiator sending the first.
    """
    return [((i % 2 == 0) == device_is_initiator) for i in range(n_flights)]


def handshake_energy(row, link, device_is_initiator, loss=0.0, burst=False,
                     i_tx=None):
    """Joules for one complete handshake, split into its three terms."""
    flights = TH.flights_of(row)
    a = LT.handshake_analysis(link, flights, [0.0] * len(flights), loss, burst)
    side = 'initiator' if device_is_initiator else 'responder'
    rec = row.client_cycles_med if device_is_initiator else row.server_cycles_med
    import device_model as DM
    cycles = DM.device_cycles(row.variant, row.kem, row.sig, side, rec)

    tx_i, rx_i, src = RADIO[link]
    if i_tx is not None:
        tx_i = i_tx
    mine = flight_direction(len(flights), device_is_initiator)
    t_tx = sum(t for t, m in zip(a['per_flight'], mine) if m)
    t_rx = sum(t for t, m in zip(a['per_flight'], mine) if not m)

    e_cpu = (cycles / F_CPU) * I_CPU * V
    e_tx = t_tx * tx_i * V
    e_rx = t_rx * rx_i * V
    return dict(cycles=cycles, t_tx=t_tx, t_rx=t_rx,
                e_cpu=e_cpu, e_tx=e_tx, e_rx=e_rx,
                e_total=e_cpu + e_tx + e_rx,
                radio_frac=(e_tx + e_rx) / (e_cpu + e_tx + e_rx),
                success=a['success'], source=src)


def per_cell(e_joules, cell='CR2032 coin'):
    c = CELLS[cell]
    return (c['mah'] / 1000 * 3600 * c['v']) / e_joules


def main():
    hs = pd.read_csv(f'{R}/handshake.csv')
    l1 = hs[(hs.kem == 'ML-KEM-512')]
    rows = []

    print('=' * 100)
    print('A. energy per handshake, by link and signature scheme')
    print('   constrained node as responder (it signs); no loss')
    print('=' * 100)
    print(f'{"link":<11}{"variant":<10}{"sig":<14}{"compute":>10}{"TX":>10}'
          f'{"RX":>10}{"total":>11}{"radio":>8}{"per CR2032":>12}')
    print('-' * 100)
    for link in ('802.15.4', 'BLE-4.2+', 'LoRa-SF7', 'LoRa-SF12'):
        for variant in ('SIG-raw', 'MUT-cert'):
            for sig in ('Falcon-512', 'ML-DSA-44'):
                g = l1[(l1.variant == variant) & (l1.sig == sig)]
                if g.empty:
                    continue
                e = handshake_energy(g.iloc[0], link, False)
                n = per_cell(e['e_total'])
                rows.append(dict(link=link, variant=variant, sig=sig,
                                 side='responder', **{k: e[k] for k in
                                 ('cycles', 't_tx', 't_rx', 'e_cpu', 'e_tx',
                                  'e_rx', 'e_total', 'radio_frac')},
                                 per_cr2032=n))
                print(f'{link:<11}{variant:<10}{sig:<14}'
                      f'{e["e_cpu"]*1e3:>9.2f}m{e["e_tx"]*1e3:>9.2f}m'
                      f'{e["e_rx"]*1e3:>9.2f}m{e["e_total"]*1e3:>10.2f}mJ'
                      f'{e["radio_frac"]*100:>7.0f}%{n:>12,.0f}')
        print()
    pd.DataFrame(rows).to_csv(f'{R}/energy.csv', index=False)

    print('=' * 100)
    print('B. where the energy goes, and why it flips')
    print('=' * 100)
    for link in ('802.15.4', 'BLE-4.2+', 'LoRa-SF7'):
        g = l1[(l1.variant == 'SIG-raw') & (l1.sig == 'Falcon-512')].iloc[0]
        e = handshake_energy(g, link, False)
        tx_i, rx_i, _ = RADIO[link]
        print(f'  {link:<11} I_tx/I_cpu = {tx_i/I_CPU:>5.1f}x   '
              f'radio share {e["radio_frac"]*100:>5.1f}%   '
              f'total {e["e_total"]*1e3:>8.2f} mJ')
    print()
    print('  The ratio of transmit current to CPU current is what decides')
    print('  whether a compact signature or a fast one saves energy, exactly as')
    print('  the ratio of airtime to compute decides latency in Theorem 2.')

    print()
    print('=' * 100)
    print('C. what a coin cell can actually deliver')
    print('=' * 100)
    for name, c in CELLS.items():
        print(f'  {name:<16} {c["mah"]:>5} mAh   max sustained ~'
              f'{c["max_pulse"]*1e3:>5.0f} mA   {c["note"]}')
    print()
    for link in ('802.15.4', 'BLE-4.2+', 'LoRa-SF7'):
        tx_i, _, _ = RADIO[link]
        ok = tx_i <= CELLS['CR2032 coin']['max_pulse']
        print(f'  {link:<11} needs {tx_i*1e3:>5.1f} mA to transmit   '
              f'{"within" if ok else "BEYOND"} a CR2032')
    print()
    print(f'  The SX1262 draws {RADIO["LoRa-SF7"][0]*1e3:.0f} mA transmitting at '
          f'+14 dBm with the optimal PA setting,')
    print(f'  and {I_TX_LORA_GENERIC*1e3:.0f} mA without it. Either exceeds what a '
          f'CR2032 can source, so a')
    print('  LoRaWAN node cannot be coin-cell powered whatever the cryptography')
    print('  costs. Energy-per-handshake is the wrong question for that link; the')
    print('  right one is how many handshakes fit in the duty cycle.')

    print()
    print('=' * 100)
    print('D. sensitivity: the generic +14 dBm PA setting')
    print('=' * 100)
    g = l1[(l1.variant == 'SIG-raw') & (l1.sig == 'Falcon-512')].iloc[0]
    for i_tx, lab in ((45e-3, 'optimal'), (I_TX_LORA_GENERIC, 'generic')):
        e = handshake_energy(g, 'LoRa-SF7', False, i_tx=i_tx)
        print(f'  SX1262 +14 dBm {lab:<8} ({i_tx*1e3:>3.0f} mA): '
              f'{e["e_total"]*1e3:>9.2f} mJ per handshake, '
              f'radio {e["radio_frac"]*100:.1f}%')
    print()
    print('written: results/energy.csv')
    thresholds()




# --------------------------------------------------------------------------
# the energy threshold is not the latency threshold
# --------------------------------------------------------------------------
def _scaled_link(rate_bps):
    """A 802.15.4-shaped link at an arbitrary PHY rate, as crossover.py does."""
    import link_model as LM
    per_byte = 8.0 / rate_bps
    LM.LINKS['__e__'] = dict(
        frames=LM.frames_154,
        t=lambda onair, pb=per_byte: onair * pb + TH.FIXED,
        link_retries=3, app_timeout=2.0, app_retx=4, duty=None, per_event=None)
    return '__e__'


def _at_rate(row, rate_bps, device_is_initiator, i_cpu, i_tx, i_rx, energy):
    import device_model as DM
    link = _scaled_link(rate_bps)
    flights = TH.flights_of(row)
    a = LT.handshake_analysis(link, flights, [0.0] * len(flights), 0.0, False)
    side = 'initiator' if device_is_initiator else 'responder'
    rec = row.client_cycles_med if device_is_initiator else row.server_cycles_med
    cyc = DM.device_cycles(row.variant, row.kem, row.sig, side, rec)
    mine = flight_direction(len(flights), device_is_initiator)
    t_tx = sum(t for t, m in zip(a['per_flight'], mine) if m)
    t_rx = sum(t for t, m in zip(a['per_flight'], mine) if not m)
    if not energy:
        return cyc / F_CPU + t_tx + t_rx
    return (cyc / F_CPU) * i_cpu * V + t_tx * i_tx * V + t_rx * i_rx * V


def crossing(row_a, row_b, device_is_initiator, energy, i_cpu=I_CPU,
             i_tx=6.40e-3, i_rx=6.53e-3, lo=1e2, hi=1e9):
    """Rate at which a and b cost the same, in latency or in energy."""
    g = lambda r: (_at_rate(row_a, r, device_is_initiator, i_cpu, i_tx, i_rx, energy)
                   - _at_rate(row_b, r, device_is_initiator, i_cpu, i_tx, i_rx, energy))
    if g(lo) * g(hi) > 0:
        return None
    for _ in range(90):
        mid = float(np.sqrt(lo * hi))
        if g(lo) * g(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return float(np.sqrt(lo * hi))


def thresholds():
    hs = pd.read_csv(f'{R}/handshake.csv')
    l1 = hs[hs.kem == 'ML-KEM-512']
    print()
    print('=' * 100)
    print('E. the energy threshold is a different rate from the latency threshold')
    print('=' * 100)
    print(f'{"variant":<11}{"node":<11}{"latency r*":>14}{"energy r*":>14}'
          f'{"ratio":>9}   cheaper below / above')
    print('-' * 100)
    out = []
    for variant in ('SIG-raw', 'SIG-cert', 'MUT-raw', 'MUT-cert'):
        for dev_init in (False, True):
            a = l1[(l1.variant == variant) & (l1.sig == 'ML-DSA-44')]
            b = l1[(l1.variant == variant) & (l1.sig == 'Falcon-512')]
            if a.empty or b.empty:
                continue
            a, b = a.iloc[0], b.iloc[0]
            rl = crossing(a, b, dev_init, energy=False)
            re_ = crossing(a, b, dev_init, energy=True)
            node = 'initiator' if dev_init else 'responder'
            def winner(energy_mode):
                hi_ = _at_rate(a, 1e9, dev_init, I_CPU, 6.40e-3, 6.53e-3, energy_mode)
                hb_ = _at_rate(b, 1e9, dev_init, I_CPU, 6.40e-3, 6.53e-3, energy_mode)
                return 'ML-DSA-44' if hi_ < hb_ else 'Falcon-512'
            fl = f'{rl/1e3:,.1f} kbit/s' if rl else 'none'
            fe = f'{re_/1e3:,.1f} kbit/s' if re_ else 'none'
            ra = f'{re_/rl:.2f}x' if (rl and re_) else '-'
            note = ('Falcon below / ML-DSA above' if (rl and re_)
                    else f'latency: {"threshold" if rl else "no threshold"}; '
                         f'energy: {winner(True)} at every rate')
            print(f'{variant:<11}{node:<11}{fl:>14}{fe:>14}{ra:>9}   {note}')
            out.append(dict(variant=variant, node=node, latency_bps=rl,
                            energy_bps=re_, ratio=(re_ / rl) if (rl and re_) else None))
    pd.DataFrame(out).to_csv(f'{R}/energy_thresholds.csv', index=False)
    print()
    print('  Energy weights airtime by the transmit current and compute by the CPU')
    print('  current; latency weights both by one. On this radio the transmit')
    print('  current is the larger, so airtime counts for more in energy than in')
    print('  time and the compact signature stays ahead to a higher rate. A design')
    print('  tuned for latency is therefore not tuned for battery life, and the')
    print('  band between the two thresholds is where the two answers disagree.')
    print()
    print('written: results/energy_thresholds.csv')


if __name__ == '__main__':
    main()

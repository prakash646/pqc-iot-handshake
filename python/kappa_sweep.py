"""kappa_sweep.py - sensitivity of the conclusions to the single device-calibration factor kappa.

The device compute model converts measured laptop cycles into Cortex-M-class cycles with one factor.
kappa is calibrated from one published on-chip measurement, so the honest question is: over what range
of kappa does the conclusion hold? This sweeps kappa and reports, per design and link, the share of
completion time spent computing, and the kappa at which compute overtakes radio (the crossover).
No ML/DL; plain parameter sweep.                                                                  """
import pandas as pd, numpy as np, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import link_model as LM
R = os.path.join(os.path.dirname(__file__), '..', 'results')

def main(kappas=(5, 10, 19.4, 40, 80, 160), runs=120):
    hs = pd.read_csv(f'{R}/handshake.csv'); bc = pd.read_csv(f'{R}/bench_cycles.csv', comment='#')
    km = sum(float(bc[(bc.scheme == 'ML-KEM-512') & (bc.op == o)]['median'].iloc[0]) for o in ('keygen', 'encaps', 'decaps'))
    base = 4.46e6 / km
    for sch in bc.scheme.unique():
        p = f'{R}/raw_sign_{sch}.csv'
        if os.path.exists(p): LM.RAW[sch] = pd.read_csv(p).sign_cycles.values.astype(float)
        m = bc[(bc.scheme == sch) & (bc.op == 'sign')]
        if len(m): LM.MED[sch] = float(m['median'].iloc[0])
    sel = [('KEM-raw', 'ML-KEM-512', '-'), ('SIG-raw', 'ML-KEM-512', 'Falcon-512'), ('SIG-cert', 'ML-KEM-512', 'ML-DSA-44'),
           ('MUT-raw', 'ML-KEM-512', 'ML-DSA-44'), ('MUT-raw', 'ML-KEM-512', 'Falcon-512'), ('RES-PSK', '-', '-')]
    rows = []
    for v, k, s in sel:
        r = hs[(hs.variant == v) & (hs.kem == k) & (hs.sig == s)].iloc[0]
        for kap in kappas:
            for link in ('802.15.4', 'BLE-4.2+', 'LoRa-SF7'):
                for dev_init in (True, False):
                    lat, air, cmp_ = [], [], []
                    for _ in range(runs):
                        fl, comp = LM.per_flight_compute(r, dev_init, LM.RAW.get(s) if s != '-' else None, LM.MED.get(s, 0), kap)
                        ok, t, a = LM.handshake(link, fl, comp, LM.Chan(0.0, False))
                        if ok: lat.append(t); air.append(a); cmp_.append(sum(comp))
                    lat, air, cm = np.median(lat), np.median(air), np.median(cmp_)
                    rows.append(dict(variant=v, kem=k, sig=s, kappa=kap, link=link, device='initiator' if dev_init else 'responder',
                                     lat_med=lat, airtime=air, compute=cm, radio_and_wait=lat - cm, compute_share=cm / lat))
    d = pd.DataFrame(rows); d.to_csv(f'{R}/kappa_sweep.csv', index=False)
    print('baseline kappa = %.1f' % base)
    for link in ('802.15.4', 'BLE-4.2+', 'LoRa-SF7'):
        q = d[(d.link == link) & (d.device == 'initiator')]
        for (v, s), g in q.groupby(['variant', 'sig'], sort=False):
            g = g.sort_values('kappa'); over = g[g.compute > g.radio_and_wait]
            cross = f'{over.kappa.iloc[0]:.0f}' if len(over) else '>%.0f' % g.kappa.max()
            print(f'{link:10s} {v:8s} {s:12s} compute share at kappa=19.4: {g[np.isclose(g.kappa, 19.4)].compute_share.iloc[0]*100:5.1f} %   crossover kappa: {cross}')

if __name__ == '__main__': main()

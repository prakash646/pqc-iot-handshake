"""link_model.py - Monte-Carlo model of PQC handshake delivery over constrained IoT links.

Inputs  : results/handshake.csv   (REAL per-flight byte counts + compute cycles from the C prototype)
          results/bench_cycles.csv, results/raw_sign_*.csv (REAL signing-latency samples)
Output  : results/link_results.csv
Improves on prior analytical models (e.g. Sakk et al. 2026) by adding: per-frame header overhead,
link-layer ARQ, application-layer retransmission with back-off, bursty (Gilbert-Elliott) loss,
LoRaWAN duty-cycle, and measured (not assumed) compute cost including the signing-latency tail.
No ML/DL is used anywhere. All radio constants are ASSUMPTIONS listed in LINKS below.        """
import numpy as np, pandas as pd, math, sys, os
rng = np.random.default_rng(2026)
import multiprocessing as _mp
R = os.path.join(os.path.dirname(__file__), '..', 'results')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import device_model as DM
from op_composition import COMP

MEASURED = os.environ.get('PQC_DEVICE_MODEL', 'measured') == 'measured'

# ---------------- device compute model ----------------
X86_HZ = 2.1e9                 # measured TSC frequency of the benchmark machine
KAPPA  = 17.0                  # x86-cycle -> Cortex-M0+ cycle factor, calibrated on ML-KEM-512
                               # (published 35.7 ms @125 MHz = 4.46 Mcyc vs 0.26 Mcyc measured here)
DEV_HZ = 64e6                  # assumed MCU clock
def dev_seconds(cyc, kappa=None): return cyc * (KAPPA if kappa is None else kappa) / DEV_HZ

# ---------------- link models ----------------
def frames_154(nbytes):        # 6LoWPAN fragmentation over IEEE 802.15.4, 99 B payload per frame, 11 B IP/UDP/CoAP hdr
    n = nbytes + 11; return [min(99, n - i) + 5 + 23 + 6 for i in range(0, n, 99)]      # on-air bytes incl. PHY(6)
def t_154(onair): return onair * 32e-6 + 1.12e-3 + 0.128e-3 + 0.736e-3                  # airtime + CSMA + ACK + turnaround
def frames_ble(nbytes):  n = nbytes + 4; return [min(244, n - i) + 10 + 7 for i in range(0, n, 244)]   # LL10 + L2CAP4+ATT3
def t_ble(onair): return onair * 8e-6 + 150e-6 + 80e-6 + 150e-6
def lora_toa(pl, sf, bw=125e3, cr=1):
    ts = 2**sf / bw; de = 1 if sf >= 11 else 0
    n = 8 + max(math.ceil((8*pl - 4*sf + 28 + 16) / (4 * (sf - 2*de))) * (cr + 4), 0)
    return (12.25 + n) * ts
def frames_lora(nbytes, cap): return [min(cap, nbytes - i) + 13 for i in range(0, nbytes, cap)]

LINKS = {
 '802.15.4':   dict(frames=frames_154, t=t_154, link_retries=3, app_timeout=2.0, app_retx=4, duty=None, per_event=None),
 'BLE-4.2+':   dict(frames=frames_ble, t=t_ble, link_retries=7, app_timeout=2.0, app_retx=0, duty=None, per_event=4, interval=0.030),
 'LoRa-SF7':   dict(frames=lambda n: frames_lora(n, 222), t=lambda b: lora_toa(b, 7),  link_retries=0, app_timeout=5.0, app_retx=3, duty=0.01, per_event=None),
 'LoRa-SF12':  dict(frames=lambda n: frames_lora(n, 51),  t=lambda b: lora_toa(b, 12), link_retries=0, app_timeout=30.0, app_retx=3, duty=0.01, per_event=None),
}

# ---------------- channel ----------------
class Chan:
    """Gilbert-Elliott channel. burst=False -> i.i.d. loss with the same average."""
    def __init__(s, avg, burst):
        s.iid = (not burst) or avg == 0
        s.avg = avg; s.bad = False
        s.p_gb, s.p_bg, s.l_g, s.l_b = 0.02, 0.10, 0.0, min(1.0, avg * (0.12 / 0.02) if avg else 0)   # stationary P(bad)=1/6
        s.l_b = min(1.0, avg * 6.0)
    def lost(s):
        if s.iid: return rng.random() < s.avg
        if s.bad:
            if rng.random() < s.p_bg: s.bad = False
        else:
            if rng.random() < s.p_gb: s.bad = True
        return rng.random() < (s.l_b if s.bad else s.l_g)

def tx_flight(link, size, chan, st, party, tnow, start=0):
    """Send one flight of `size` bytes from `party`, beginning at frame index `start`.
    Returns (ok, new_time, airtime, index_of_failed_frame). Handles link ARQ, duty cycle and BLE pacing."""
    L = LINKS[link]; air = 0.0; t = tnow; fr = L['frames'](size)
    for idx in range(start, len(fr)):
        dt = L['t'](fr[idx]); ok = False
        for a in range(L['link_retries'] + 1):
            if L['duty']:
                t = max(t, st[party]); st[party] = t + dt / L['duty']      # off-time = ToA*(1/duty - 1) + ToA
            t += dt; air += dt
            if not chan.lost(): ok = True; break
        if not ok: return False, t, air, idx
    if L.get('per_event'):                                   # BLE connection-event pacing
        nev = math.ceil((len(fr) - start) / L['per_event']); t = max(t, tnow + nev * L['interval'])
    return True, t, air, len(fr)

def handshake(link, sizes, comp_dev_s, chan, selective=False):
    """Simulate one handshake. sizes: flight sizes in order (flight i sent by initiator if i even).
    selective=False: a failed frame forces the WHOLE message to be resent after the application timeout
    (plain CoAP / IPv6-fragmentation behaviour). selective=True: only the missing frames are resent
    (block-wise / selective-repeat transfer)."""
    L = LINKS[link]; st = {0: 0.0, 1: 0.0}; t = 0.0; air = 0.0
    for i, sz in enumerate(sizes):
        sender = i % 2; ok = False; start = 0
        for r in range(L['app_retx'] + 1):
            ok, t, a, failed = tx_flight(link, sz, chan, st, sender, t, start); air += a
            if ok: break
            if selective: start = failed
            t += L['app_timeout'] * (2 ** r)                 # exponential back-off
        if not ok: return False, t, air
        t += comp_dev_s[i] if comp_dev_s[i] else 0.0         # compute performed by receiver after flight i arrives
    return True, t, air

def _per_flight_measured(row, device_is_initiator, flights, cc, sc):
    """Device side from measured Cortex-M4 cycles; peer side from the x86 host."""
    side = 'initiator' if device_is_initiator else 'responder'
    rec = cc if device_is_initiator else sc
    dev_cyc = DM.device_cycles(row.variant, row.kem, row.sig, side, rec)
    # replace the mean signing cost by one draw, for each signature this side makes
    n_sign = COMP[row.variant][0 if device_is_initiator else 1][3]
    if n_sign and row.sig and row.sig != '-':
        mean = DM.sign_cycles_m4(row.sig)
        if mean:
            drawn = sum(DM.sign_sampler(row.sig, rng) for _ in range(n_sign))
            dev_cyc += drawn - n_sign * mean
    dev_cyc = max(dev_cyc, 0.0)
    ci = dev_cyc / DEV_HZ if device_is_initiator else cc / X86_HZ
    cr_ = sc / X86_HZ if device_is_initiator else dev_cyc / DEV_HZ
    nf = len(flights); out = [0.0] * nf
    out[0] += cr_ * 0.6 if nf >= 3 else cr_
    out[1] += ci * 0.9 if nf >= 3 else ci
    if nf >= 3: out[2] += cr_ * 0.4
    out[0] += ci * 0.1
    return flights, out

def per_flight_compute(row, device_is_initiator, sign_samples, sign_med, kappa=None):
    """Split per-party cycles over flights (receiver-side processing). Crude but explicit.

    With MEASURED=True the constrained side's cost comes from measured Cortex-M4
    cycle counts per primitive (device_model), not from scaling an x86 benchmark
    by a single constant. The kappa path is kept for the sensitivity sweep.
    """
    flights = [m for m in (row.msg1, row.msg2, row.msg3, row.msg4) if m > 0]
    cc, sc = row.client_cycles_med, row.server_cycles_med
    if MEASURED:
        return _per_flight_measured(row, device_is_initiator, flights, cc, sc)
    # initiator work is done at start (keygen) and after flight 2; responder after flight 1 (+3)
    s_extra = 0.0                                             # replace median signing cost by one sampled value (tail)
    signs_i = row.variant.startswith('MUT')                   # mutual auth: initiator signs as well
    signs_r = row.variant.startswith(('SIG', 'MUT'))          # responder signs in every signature design
    if sign_samples is not None and ((device_is_initiator and signs_i) or (not device_is_initiator and signs_r)):
        s_extra = rng.choice(sign_samples) - sign_med
    dev = lambda c: dev_seconds(c, kappa); peer = lambda c: c / X86_HZ
    if device_is_initiator: ci, cr_ = dev(max(cc + s_extra, cc * 0.01)), peer(sc)
    else:                   ci, cr_ = peer(cc), dev(max(sc + s_extra, sc * 0.01))
    nf = len(flights); out = [0.0] * nf
    out[0] += cr_ * 0.6 if nf >= 3 else cr_; out[1] += ci * 0.9 if nf >= 3 else ci
    if nf >= 3: out[2] += cr_ * 0.4 + ci * 0.0
    out[0] += ci * 0.1                                        # initiator keygen before first flight
    return flights, out

def one_row(args):
    global rng
    r, runs, kappa = args; rows = []
    import zlib; rng = np.random.default_rng(zlib.crc32(f'{r.variant}|{r.kem}|{r.sig}'.encode()))   # reproducible, independent per row
    raw = RAW; sg = r.sig if r.sig != '-' else None
    for dev_init in (True, False):
        for link in LINKS:
            for loss, burst in [(0.0, False), (0.05, False), (0.05, True), (0.10, False)]:
                for selective in ((False, True) if (loss > 0 and LINKS[link]['app_retx'] > 0) else (False,)):
                    n = runs if not (link.startswith('LoRa') and r.total_bytes > 12000) else 40
                    okc = 0; lat = []; airs = []; comps = []
                    for _ in range(n):
                        fl, comp = per_flight_compute(r, dev_init, raw.get(sg) if sg else None, MED.get(sg, 0), kappa)
                        ok, t, a = handshake(link, fl, comp, Chan(loss, burst), selective)
                        okc += ok; airs.append(a); comps.append(sum(comp))
                        if ok: lat.append(t)
                    lat = np.array(lat) if lat else np.array([np.nan])
                    rows.append(dict(variant=r.variant, kem=r.kem, sig=r.sig, level=r.level, device='initiator' if dev_init else 'responder',
                        link=link, loss=loss, burst=burst, selective=selective, runs=n, success=okc / n, lat_med=np.nanmedian(lat), lat_p95=np.nanpercentile(lat, 95),
                        airtime_mean=np.mean(airs), compute_mean=np.mean(comps), total_bytes=r.total_bytes, flights=r.flights))
    return rows

RAW = {}; MED = {}
def main(runs=300, kappa=KAPPA):
    import multiprocessing as mp
    hs = pd.read_csv(f'{R}/handshake.csv'); bc = pd.read_csv(f'{R}/bench_cycles.csv', comment='#')
    global KAPPA
    km = sum(float(bc[(bc.scheme == 'ML-KEM-512') & (bc.op == o)]['median'].iloc[0]) for o in ('keygen', 'encaps', 'decaps'))
    KAPPA = kappa = 4.46e6 / km                              # calibrated from the measured data of THIS run
    if MEASURED:
        print(f'device model: MEASURED Cortex-M4 cycles (pqm4); symmetric scale '
              f'{DM.sym_factor():.2f}; clock {DEV_HZ/1e6:.0f} MHz', file=sys.stderr)
    else:
        print(f'device model: single-kappa scaling, kappa = {KAPPA:.2f}', file=sys.stderr)
    for sch in bc.scheme.unique():
        p = f'{R}/raw_sign_{sch}.csv'
        if os.path.exists(p): RAW[sch] = pd.read_csv(p).sign_cycles.values.astype(float)
        m = bc[(bc.scheme == sch) & (bc.op == 'sign')]
        if len(m): MED[sch] = float(m['median'].iloc[0])
    sel = hs[~hs.sig.isin(['SPHINCS+-128f'])]                 # 36 kB handshakes excluded from the loss sweeps
    jobs = [(r, runs, kappa) for _, r in sel.iterrows()]
    with mp.Pool(2) as pool: out = pool.map(one_row, jobs, chunksize=1)
    pd.DataFrame([x for rows in out for x in rows]).to_csv(f'{R}/link_results.csv', index=False)

if __name__ == '__main__': main(int(sys.argv[1]) if len(sys.argv) > 1 else 300)

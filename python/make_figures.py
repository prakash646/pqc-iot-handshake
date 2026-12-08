"""make_figures.py - figures and summary tables for the final report (matplotlib only, no ML/DL)."""
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, os
R = os.path.join(os.path.dirname(__file__), '..', 'results'); F = os.path.join(os.path.dirname(__file__), '..', 'figures')
os.makedirs(F, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 200, 'font.family': 'DejaVu Sans'})
C = {'a': '#1b4965', 'b': '#e07a1f', 'c': '#5fa8d3', 'd': '#8c8c8c', 'e': '#2a9d8f', 'f': '#c1121f', 'g': '#7b2cbf'}
hs = pd.read_csv(f'{R}/handshake.csv'); bc = pd.read_csv(f'{R}/bench_cycles.csv', comment='#')
sz = pd.read_csv(f'{R}/sizes.csv'); L = pd.read_csv(f'{R}/link_results.csv')
ic = pd.read_csv(f'{R}/icount.csv') if os.path.exists(f'{R}/icount.csv') else None
KS = pd.read_csv(f'{R}/kappa_sweep.csv') if os.path.exists(f'{R}/kappa_sweep.csv') else None
def lab(v, k, s): return v + ' | ' + (k if k != '-' else 'PSK') + ('' if s == '-' else ' + ' + s)

# ---- Fig 5.1 per-operation cycles ----
order = ['ML-KEM-512', 'ML-KEM-768', 'ML-KEM-1024', 'HQC-128', 'ML-DSA-44', 'ML-DSA-65', 'ML-DSA-87', 'Falcon-512', 'Falcon-1024', 'SPHINCS+-128f', 'SPHINCS+-128s']
ops = bc[bc.op.isin(['keygen', 'encaps', 'decaps', 'sign', 'verify'])]
fig, ax = plt.subplots(figsize=(7.2, 3.4)); w = 0.16
for j, (op, col) in enumerate(zip(['keygen', 'encaps', 'decaps', 'sign', 'verify'], [C['a'], C['c'], C['e'], C['b'], C['f']])):
    v = [ops[(ops.scheme == s) & (ops.op == op)]['median'].mean() for s in order]
    ax.bar(np.arange(len(order)) + (j - 2) * w, v, w, color=col, label=op)
ax.set_yscale('log'); ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=35, ha='right', fontsize=7)
ax.set_ylabel('median cycles (log scale)'); ax.legend(ncol=5, frameon=False, fontsize=7, loc='upper left')
ax.set_title('Per-operation cost of the primitives (portable C, pinned core, 3 runs)', fontsize=9)
fig.tight_layout(); fig.savefig(f'{F}/fig_cycles.png'); plt.close()

# ---- Fig 5.2 signing tail ----
fig, ax = plt.subplots(figsize=(5.6, 3.2))
for s, col in [('ML-DSA-44', C['b']), ('ML-DSA-65', C['f']), ('Falcon-512', C['a'])]:
    d = pd.read_csv(f'{R}/raw_sign_{s}.csv').sign_cycles.values.astype(float); v = np.sort(d) / np.median(d)
    ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=col, label=f'{s}  (n={len(v)})')
ax.set_xscale('log'); ax.set_xlabel('signing time / median signing time'); ax.set_ylabel('empirical CDF')
ax.legend(frameon=False, fontsize=8); ax.set_title('Signing-time tail from rejection sampling', fontsize=9)
fig.tight_layout(); fig.savefig(f'{F}/fig_signtail.png'); plt.close()

# ---- Fig 5.3 instruction counts vs cycles ----
if ic is not None:
    m = bc[bc.op.isin(['keygen', 'encaps', 'decaps', 'sign', 'verify'])][['scheme', 'op', 'median']].merge(ic, on=['scheme', 'op'])
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.scatter(m['median'], m.instructions, s=18, color=C['a'], zorder=3)
    lo, hi = m['median'].min() * 0.6, m['median'].max() * 1.6; x = np.array([lo, hi])
    r = (m.instructions / m['median']).median()
    ax.plot(x, r * x, color=C['b'], lw=1.2, label=f'{r:.1f} instructions per measured cycle')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('median measured cycles'); ax.set_ylabel('retired instructions (callgrind)')
    ax.legend(frameon=False, fontsize=8); ax.set_title('Timing cross-check: instructions track measured cycles', fontsize=9)
    fig.tight_layout(); fig.savefig(f'{F}/fig_icount.png'); plt.close()

# ---- Fig 5.4 handshake bytes, level 1 ----
d = hs[(hs.level == 1) & (~hs.sig.isin(['SPHINCS+-128f', 'Falcon-padded-512'])) & (hs.kem != 'HQC-128')].copy()
d['lab'] = [lab(v, k, s) for v, k, s in zip(d.variant, d.kem, d.sig)]
d = d.sort_values('total_bytes', ascending=False)
fig, ax = plt.subplots(figsize=(7.2, 4.6)); y = np.arange(len(d))
ax.barh(y, d.c2s_bytes, color=C['a'], label='device (initiator) to gateway'); ax.barh(y, d.s2c_bytes, left=d.c2s_bytes, color=C['b'], label='gateway to device')
ax.set_yticks(y); ax.set_yticklabels(d.lab, fontsize=6.5); ax.set_xlabel('bytes on the wire per handshake')
ax.legend(frameon=False, fontsize=7, loc='center right')
for i, v in enumerate(d.total_bytes): ax.text(v + 180, i, f'{v:,}', va='center', fontsize=6.5)
ax.set_xlim(0, d.total_bytes.max() * 1.14); ax.set_title('Measured handshake size, NIST level 1 (ML-KEM-512 designs)', fontsize=9)
fig.tight_layout(); fig.savefig(f'{F}/fig_bytes.png'); plt.close()

# ---- Fig 5.5 radio vs compute, 802.15.4 ----
q = L[(L.loss == 0) & (L.device == 'initiator') & (L.link == '802.15.4') & (L.level == 1) & (L.kem != 'HQC-128') & (~L.sig.isin(['SPHINCS+-128f', 'SPHINCS+-128s', 'Falcon-padded-512']))].copy()
q['lab'] = [lab(v, k, s) for v, k, s in zip(q.variant, q.kem, q.sig)]; q = q.drop_duplicates('lab').sort_values('lat_med', ascending=False)
fig, ax = plt.subplots(figsize=(7.2, 4.6)); y = np.arange(len(q))
ax.barh(y, q.lat_med - q.compute_mean, color=C['c'], label='radio time and channel access')
ax.barh(y, q.compute_mean, left=q.lat_med - q.compute_mean, color=C['b'], label='device compute (Cortex-M estimate)')
ax.set_yticks(y); ax.set_yticklabels(q.lab, fontsize=6.5); ax.set_xlabel('seconds to complete the handshake')
ax.legend(frameon=False, fontsize=7, loc='center right'); ax.set_title('Where the time goes on IEEE 802.15.4 (no loss, device is initiator)', fontsize=9)
fig.text(0.99, 0.01, 'SPHINCS+ designs omitted: 100 to 360 s, off this scale', ha='right', fontsize=6, color=C['d'])
fig.tight_layout(rect=[0, 0.03, 1, 1]); fig.savefig(f'{F}/fig_share.png'); plt.close()

# ---- Fig 5.6 burst vs iid, 802.15.4 ----
bb = L[(L.link == '802.15.4') & (L.device == 'initiator') & (L.loss == 0.05) & (L.level == 1) & (L.kem == 'ML-KEM-512') & (L.selective == False)]
bb = bb[bb.sig.isin(['-', 'ML-DSA-44', 'Falcon-512'])].copy(); bb['lab'] = bb.variant + ' + ' + bb.sig.replace('-', 'no sig').str.replace('ML-DSA-44', 'DSA').str.replace('Falcon-512', 'Falcon')
labs = [l for l in dict.fromkeys(bb.lab)]
fig, ax = plt.subplots(figsize=(7.2, 3.2)); x = np.arange(len(labs)); w = 0.2
for j, (burst, col, nm) in enumerate([(False, C['c'], 'i.i.d. median'), (True, C['a'], 'bursty median')]):
    ax.bar(x + (j - 1.5) * w, [bb[(bb.lab == l) & (bb.burst == burst)].lat_med.mean() for l in labs], w, color=col, label=nm)
for j, (burst, col, nm) in enumerate([(False, C['b'], 'i.i.d. 95th pct'), (True, C['f'], 'bursty 95th pct')]):
    ax.bar(x + (j + 0.5) * w, [bb[(bb.lab == l) & (bb.burst == burst)].lat_p95.mean() for l in labs], w, color=col, label=nm)
ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=6.5, rotation=18, ha='right'); ax.set_ylabel('completion time (s)')
ax.legend(frameon=False, fontsize=7, ncol=2); ax.set_title('IEEE 802.15.4 at 5 % average frame loss: bursts hit the tail', fontsize=9)
fig.tight_layout(); fig.savefig(f'{F}/fig_burst154.png'); plt.close()

# ---- Fig 5.7 LoRa sweep ----
sets = [('SIG-cert', 'ML-KEM-512', 'ML-DSA-44', C['b'], '-'), ('SIG-raw', 'ML-KEM-512', 'Falcon-512', C['a'], '-'),
        ('KEM-raw', 'ML-KEM-512', '-', C['e'], '-'), ('RES-PSK', '-', '-', C['g'], '--')]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3))
for v, k, s, col, ls in sets:
    d2 = L[(L.variant == v) & (L.kem == k) & (L.sig == s) & (L.link == 'LoRa-SF7') & (L.device == 'initiator') & (~L.burst) & (~L.selective)].sort_values('loss')
    if d2.empty: continue
    axs[0].plot(d2.loss * 100, d2.success * 100, marker='o', ms=3, color=col, ls=ls, label=lab(v, k, s))
    axs[1].plot(d2.loss * 100, d2.lat_med / 60, marker='o', ms=3, color=col, ls=ls)
axs[0].set_xlabel('frame loss rate (%)'); axs[0].set_ylabel('handshake success (%)')
axs[1].set_xlabel('frame loss rate (%)'); axs[1].set_ylabel('median completion time (min)'); axs[1].set_yscale('log')
axs[0].legend(frameon=False, fontsize=5.5, loc='lower left'); fig.suptitle('LoRaWAN SF7 with the 1 % duty cycle', fontsize=9)
fig.tight_layout(); fig.savefig(f'{F}/fig_success_lora.png'); plt.close()

# ---- Fig 5.8 selective repeat ----
sr = L[(L.loss == 0.05) & (L.device == 'initiator') & (L.level == 1) & (L.kem == 'ML-KEM-512') & (~L.burst) & (L.link.isin(['802.15.4', 'LoRa-SF7']))]
sr = sr[sr.sig.isin(['-', 'ML-DSA-44', 'Falcon-512'])]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1))
for ax2, link in zip(axs, ['802.15.4', 'LoRa-SF7']):
    g = sr[sr.link == link].copy(); g['lab'] = g.variant + ' + ' + g.sig.replace('-', 'no sig').str.replace('ML-DSA-44', 'DSA').str.replace('Falcon-512', 'Falcon')
    labs2 = [l for l in dict.fromkeys(g.lab)]; x = np.arange(len(labs2)); w = 0.35
    f_ = 1.0 if link == '802.15.4' else 1 / 60.0
    for j, (sel, col, nm) in enumerate([(False, C['f'], 'whole message resent'), (True, C['e'], 'only missing frames resent')]):
        ax2.bar(x + (j - 0.5) * w, [g[(g.lab == l) & (g.selective == sel)].lat_med.mean() * f_ for l in labs2], w, color=col, label=nm)
    ax2.set_xticks(x); ax2.set_xticklabels(labs2, fontsize=6, rotation=30, ha='right'); ax2.set_title(link, fontsize=8.5)
    ax2.set_ylabel('median completion (s)' if link == '802.15.4' else 'median completion (min)')
axs[0].legend(frameon=False, fontsize=6.5)
fig.suptitle('Effect of selective retransmission at 5 % frame loss', fontsize=9); fig.tight_layout(); fig.savefig(f'{F}/fig_selective.png'); plt.close()

# ---- Fig 5.9 kappa sweep ----
if KS is not None:
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1))
    for ax2, link in zip(axs, ['802.15.4', 'BLE-4.2+']):
        for (v, s), col in zip([('KEM-raw', '-'), ('SIG-cert', 'ML-DSA-44'), ('MUT-raw', 'ML-DSA-44'), ('MUT-raw', 'Falcon-512')], [C['e'], C['b'], C['a'], C['f']]):
            g = KS[(KS.variant == v) & (KS.sig == s) & (KS.link == link) & (KS.device == 'initiator')].sort_values('kappa')
            if g.empty: continue
            ax2.plot(g.kappa, g.compute_share * 100, marker='o', ms=3, color=col, label=lab(v, 'ML-KEM-512' if v != 'RES-PSK' else '-', s))
        ax2.axvline(19.4, color=C['d'], lw=0.8, ls=':'); ax2.text(19.4, 4, ' calibrated', fontsize=6, color=C['d'])
        ax2.axhline(50, color=C['d'], lw=0.6, ls='--'); ax2.set_xscale('log'); ax2.set_xlabel('device slowdown factor $\\kappa$')
        ax2.set_ylabel('share of time spent computing (%)'); ax2.set_title(link, fontsize=8.5); ax2.set_ylim(0, 100)
    h, lg = axs[0].get_legend_handles_labels()
    fig.legend(h, lg, frameon=False, fontsize=6.5, ncol=2, loc='lower center', bbox_to_anchor=(0.5, -0.01))
    fig.suptitle('Sensitivity to the device calibration factor (no loss)', fontsize=9)
    fig.tight_layout(rect=[0, 0.13, 1, 1]); fig.savefig(f'{F}/fig_kappa.png'); plt.close()
print('figures written:', sorted(os.listdir(F)))

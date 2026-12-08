"""Lead figure: which signature scheme is cheaper, as a function of link rate."""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, '..', 'results')
F = os.path.join(HERE, '..', 'figures')
os.makedirs(F, exist_ok=True)

plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6})

RADIOS = [('LoRaWAN\nSF12', 250), ('LoRaWAN\nSF7', 5470), ('IEEE\n802.15.4', 250e3), ('BLE', 1e6)]

STYLE = {'SIG-raw': ('-', 'tab:blue'), 'SIG-cert': ('--', 'tab:blue'),
         'MUT-raw': ('-', 'tab:red'),  'MUT-cert': ('--', 'tab:red')}


def main():
    df = pd.read_csv(f'{R}/crossover.csv')
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    for ax, dev, title in zip(axes, ('initiator', 'responder'),
                              ('(a) constrained node is the initiator',
                               '(b) constrained node is the responder')):
        g = df[df.device == dev]
        for variant, (ls, c) in STYLE.items():
            s = g[g.variant == variant].sort_values('rate_bps')
            if s.empty:
                continue
            ax.plot(s.rate_bps, s.ratio, ls, color=c, lw=1.2, label=variant)
        ax.axhline(1.0, color='0.3', lw=0.7, zorder=0)
        for name, r in RADIOS:
            ax.axvline(r, color='0.8', lw=0.6, zorder=0)
            ax.text(r, 0.325, name, ha='center', va='bottom', fontsize=5.5, color='0.35')
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlim(2e2, 8e7); ax.set_ylim(0.30, 4.0)
        ax.set_yticks([0.5, 1, 2, 4]); ax.set_yticklabels(['0.5', '1', '2', '4'])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel('link rate (bit/s)')
        ax.set_title(title, fontsize=8)
        ax.grid(alpha=0.25, lw=0.4)
    axes[0].set_ylabel('Falcon-512 time / ML-DSA-44 time')
    axes[0].text(6e2, 0.70, 'Falcon-512 cheaper', fontsize=6.5, color='0.25')
    axes[0].text(6e2, 1.25, 'ML-DSA-44 cheaper', fontsize=6.5, color='0.25')
    axes[1].legend(frameon=False, fontsize=6.5, loc='upper left', ncol=2,
                   columnspacing=0.9, handlelength=1.6)
    fig.tight_layout(pad=0.4)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{F}/crossover.{ext}', dpi=300, bbox_inches='tight')
    print('wrote figures/crossover.pdf and .png')


if __name__ == '__main__':
    main()

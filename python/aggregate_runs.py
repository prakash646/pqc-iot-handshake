"""aggregate_runs.py - merge the repeated pinned-core benchmark runs (results/runs/r*/) into the
final dataset: median of per-run medians, run-to-run spread, pooled raw signing samples."""
import pandas as pd, glob, os, shutil, numpy as np
R = os.path.join(os.path.dirname(__file__), '..', 'results'); runs = sorted(glob.glob(f'{R}/runs/r*/'))
dfs = [pd.read_csv(f + 'bench_cycles.csv', comment='#') for f in runs]
key = ['scheme', 'op']; num = ['min', 'median', 'mean', 'p95', 'p99', 'max', 'cv']
cat = pd.concat([d.assign(run=i) for i, d in enumerate(dfs)])
agg = cat.groupby(key, sort=False).agg(n=('n', 'sum'), min=('min', 'min'), median=('median', 'median'), mean=('mean', 'median'), p95=('p95', 'median'),
      p99=('p99', 'median'), max=('max', 'max'), cv=('cv', 'median'), stack_bytes=('stack_bytes', 'max'),
      spread=('median', lambda x: (x.max() - x.min()) / x.median() if x.median() else 0)).reset_index()
agg.to_csv(f'{R}/bench_cycles.csv', index=False)
shutil.copy(runs[0] + 'sizes.csv', f'{R}/sizes.csv')
for p in glob.glob(runs[0] + 'raw_sign_*.csv'):
    nm = os.path.basename(p); pd.concat([pd.read_csv(f + nm) for f in runs]).to_csv(f'{R}/{nm}', index=False)
ops = agg[agg.op.isin(['keygen', 'encaps', 'decaps', 'sign', 'verify'])]
print('runs merged:', len(runs), '| median run-to-run spread of medians: %.1f %%' % (100 * ops.spread.median()), '| worst: %.1f %% (%s %s)' % (100 * ops.spread.max(), *ops.loc[ops.spread.idxmax(), ['scheme', 'op']]))

"""Post-hoc analysis of the LOFO experiments:
- 95% CIs for flake-balanced accuracy by bootstrapping flakes within class
- flake-level label-permutation control (null distribution) for the fast models (physics_LR, PCA10_LR)
- flake-level majority-vote accuracy
Outputs results/summary_all.csv"""
import sys, numpy as np, pandas as pd
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import experiments as E
O = E.O
EXPS = ['E2_low', 'E3_low_withinmap', 'E1_high_binary', 'E1_high_3class']

def boot_ci(pf, B=2000, seed=0):
    rng = np.random.default_rng(seed); vals = []
    groups = {c: g.c.to_numpy() for c, g in pf.groupby('y')}
    for _ in range(B):
        vals.append(np.mean([rng.choice(v, len(v)).mean() for v in groups.values()]))
    return np.percentile(vals, [2.5, 97.5])

def flake_vote(y, pred, flakes):
    df = pd.DataFrame({'y': y, 'p': pred, 'f': flakes})
    v = df.groupby(['f', 'y']).p.agg(lambda s: s.value_counts().idxmax()).reset_index()
    v['c'] = v.y == v.p; return v.groupby('y').c.mean().mean(), int(v.c.sum()), len(v)

def permutation_null(exp, model, n_perm=200, seed=0):
    res = 'high' if exp.startswith('E1') else 'low'
    X, w, F = E.load(res); idx, y, flakes = E.select(exp, F)
    if res == 'high': X = 0.5 * (X[:, :-1:2] + X[:, 1::2]); w = 0.5 * (w[:-1:2] + w[1::2])
    Fs = F.iloc[idx]; Xs = E.preprocess(X[idx], w) if model == 'PCA10_LR' else None
    feat = Fs[E.PHYS].to_numpy(float)
    # permute labels at the level of flake-state units (keeps spectra of one unit together)
    unit = pd.Series(flakes).astype(str) + '|' + pd.Series(y).astype(str)
    units = unit.unique(); ulab = pd.Series(y, index=unit.values).groupby(level=0).first()
    rng = np.random.default_rng(seed); null = []
    for _ in range(n_perm):
        perm = dict(zip(units, rng.permutation(ulab.loc[units].to_numpy())))
        yp = np.array([perm[u] for u in unit])
        pred = E.lofo(model, Xs, feat, yp, flakes, 1.0)
        null.append(E.flake_balanced(yp, pred, flakes)[0])
    return np.array(null)

if __name__ == '__main__':
    rows = []
    for exp in EXPS:
        try:
            S = pd.read_csv(O + f'{exp}_summary.csv'); P = pd.read_csv(O + f'{exp}_perflake.csv')
            z = np.load(O + f'{exp}_predictions.npz', allow_pickle=True)
        except FileNotFoundError:
            continue
        nulls = {}
        if '--perm' in sys.argv:
            for m in ['physics_LR', 'PCA10_LR']:
                nulls[m] = permutation_null(exp, m, n_perm=int(sys.argv[sys.argv.index('--perm') + 1]))
                np.save(O + f'{exp}_{m}_null.npy', nulls[m])
        for _, r in S.iterrows():
            pf = P[P.model == r.model]; lo, hi = boot_ci(pf)
            fv, nc, nu = flake_vote(z['y'], z[r.model], z['flakes']) if r.model in z.files else (np.nan, 0, 0)
            d = dict(experiment=exp, model=r.model, acc=r.flake_balanced_acc, ci_lo=lo, ci_hi=hi, chance=1 / len(set(z['y'])),
                     flake_vote_acc=fv, flakes_correct=f'{nc}/{nu}', n_spectra=r.n_spectra, classes=r.classes)
            try:
                null = nulls.get(r.model, np.load(O + f'{exp}_{r.model}_null.npy'))
                d['perm_p'] = (1 + np.sum(null >= r.flake_balanced_acc)) / (1 + len(null)); d['null_95pct'] = np.percentile(null, 95)
            except FileNotFoundError: pass
            rows.append(d)
    R = pd.DataFrame(rows); R.to_csv(O + 'summary_all.csv', index=False)
    pd.set_option('display.width', 250); print(R.round(3).to_string(index=False))

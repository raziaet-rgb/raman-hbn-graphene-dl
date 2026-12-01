"""Leave-one-flake-out (LOFO) classification of the graphene dielectric environment from Raman spectra.

Design choices (all deliberate, see report):
- Unit of independence = flake. Every fold holds out ALL spectra of one flake (both before/after states).
- At most CAP spectra per flake-state, so large maps cannot dominate; class- and flake-balanced training weights.
- The 1300-1420 cm-1 window (hBN E2g + graphene D) is MASKED by linear interpolation, so models must use graphene
  G/2D bands rather than simply detecting hBN.
- Random spectral shifts during CNN training make it insensitive to wavenumber-axis offsets between saved files.
- Metric = flake-balanced accuracy: per-flake accuracy, averaged within class, then across classes (chance = 1/K).
Usage: python experiments.py <experiment> [--quick]
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sys, json, time, numpy as np, pandas as pd, torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
torch.set_num_threads(2)
from paths import DATA_DIR as D, OUT_DIR as O
CAP = 300; MASK = (1300, 1420)
PHYS = ['G_fwhm', '2D_fwhm', 'I2D_IG', 'A2D_AG', 'w2D_minus_wG']
PHYS_POS = PHYS + ['G_pos', '2D_pos']

def load(res):
    X = np.load(D + f'X_{res}.npy'); w = np.load(D + f'axis_{res}.npy'); F = pd.read_csv(D + f'features_{res}.csv')
    return X, w, F

def modpoly_baseline(Z, w, deg=5, iters=60):
    """Iterative modified-polynomial baseline (Lieber & Mahadevan-Jansen 2003), vectorized over spectra."""
    t = (w - w.mean()) / (w.max() - w.min()); A = np.vander(t, deg + 1); P = np.linalg.pinv(A)
    Y = Z.copy()
    for _ in range(iters):
        B = (Y @ P.T) @ A.T; Y = np.minimum(Y, B)
    return B

def preprocess(X, w, mask=True, baseline=True, graphene_only=False):
    Z = X.astype('float64')
    if baseline: Z = Z - modpoly_baseline(Z, w)
    else: Z = Z - np.percentile(Z, 5, axis=1, keepdims=True)
    if mask:
        lo, hi = MASK; m = (w >= lo) & (w <= hi)
        a = Z[:, (w >= lo - 10) & (w < lo)].mean(1); b = Z[:, (w > hi) & (w <= hi + 10)].mean(1)
        t = (w[m] - lo) / (hi - lo); Z[:, m] = a[:, None] * (1 - t) + b[:, None] * t
    if graphene_only:   # keep 1480-2850 cm-1 and also mask the polymer-residue band near 1730 cm-1
        for lo, hi in [(1700, 1760)]:
            m = (w >= lo) & (w <= hi); a = Z[:, (w >= lo - 10) & (w < lo)].mean(1); b = Z[:, (w > hi) & (w <= hi + 10)].mean(1)
            t = (w[m] - lo) / (hi - lo); Z[:, m] = a[:, None] * (1 - t) + b[:, None] * t
        Z[:, w < 1480] = Z[:, [np.argmin(np.abs(w - 1480))]]; Z[:, w > 2850] = Z[:, [np.argmin(np.abs(w - 2850))]]
    ref = (w >= 1500) & (w <= 2800) & ~((w >= MASK[0]) & (w <= MASK[1]))
    Z = Z / np.maximum(Z[:, ref].max(1, keepdims=True), 1e-9)
    return Z.astype('float32')

def select(exp, F):
    ok = F.graphene_ok & ~F.likely_multilayer if not exp.endswith('_withML') else F.graphene_ok
    base = exp.replace('_withML', '')
    if base in ('E1_high_3class', 'E1_high_binary'):
        keep = ['BOT', 'ENC', 'TOP'] if base == 'E1_high_3class' else ['BOT', 'ENC']
        sel = ok & F.state.isin(keep) & F.hbn_present; y = F.state
    elif base == 'E2_low':
        sel = ok & (((F.state == 'BARE') & ~F.hbn_present) | ((F.state == 'BOT') & F.hbn_present)); y = F.state
    elif base == 'E3_low_withinmap':
        sel = ok & (F.state == 'BOT'); y = np.where(F.hbn_present, 'ON_hBN', 'OFF_hBN')
        y = pd.Series(y, index=F.index)
    else: raise ValueError(exp)
    idx = np.where(sel.to_numpy())[0]
    # cap per flake-state (deterministic)
    rng = np.random.default_rng(0); keep_idx = []
    g = pd.DataFrame({'i': idx, 'k': F.flake.to_numpy()[idx] + '|' + np.asarray(y)[idx]})
    for _, grp in g.groupby('k'):
        ii = grp.i.to_numpy(); keep_idx.append(rng.choice(ii, min(CAP, len(ii)), replace=False))
    idx = np.sort(np.concatenate(keep_idx))
    return idx, np.asarray(y)[idx], F.flake.to_numpy()[idx]

def weights(y, flakes):
    df = pd.DataFrame({'y': y, 'f': flakes}); n_fs = df.groupby(['y', 'f']).y.transform('size'); n_f = df.groupby('y').f.transform('nunique')
    w = 1.0 / (n_fs * n_f); return (w / w.mean()).to_numpy()

def flake_balanced(y, pred, flakes):
    df = pd.DataFrame({'y': y, 'p': pred, 'f': flakes}); df['c'] = df.y == df.p
    pf = df.groupby(['y', 'f']).c.mean().reset_index()
    return pf.groupby('y').c.mean().mean(), pf

class CNN(nn.Module):
    def __init__(s, k):
        super().__init__()
        def blk(i, o, ks): return [nn.Conv1d(i, o, ks, padding=ks // 2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2)]
        s.f = nn.Sequential(*blk(1, 16, 9), *blk(16, 32, 7), *blk(32, 64, 5), *blk(64, 64, 3))
        s.h = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, k))
    def forward(s, x): return s.h(s.f(x[:, None, :]).mean(-1))

def train_cnn(Xtr, ytr, wtr, k, step, seed, shift=True, epochs=25):
    torch.manual_seed(seed); np.random.seed(seed)
    net = CNN(k); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    Xt = torch.tensor(Xtr); yt = torch.tensor(ytr, dtype=torch.long); wt = torch.tensor(wtr, dtype=torch.float32)
    max_shift = int(round(15 / step)) if shift else 0
    for ep in range(epochs):
        net.train(); perm = torch.multinomial(wt, len(wt), replacement=True)
        for b in perm.split(128):
            xb = Xt[b]
            if max_shift:
                s = np.random.randint(-max_shift, max_shift + 1); xb = torch.roll(xb, s, dims=1)
                xb = xb * (1 + 0.1 * torch.randn(len(b), 1)) + 0.01 * torch.randn_like(xb)
            loss = nn.functional.cross_entropy(net(xb), yt[b]); opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); return net

def predict(net, X):
    with torch.no_grad(): return net(torch.tensor(X)).argmax(1).numpy()

def lofo(model, Xs, Feat, y, flakes, step, seeds=(0,), shift=True, config=None):
    classes = sorted(set(y)); yi = np.array([classes.index(v) for v in y]); pred = np.empty(len(y), dtype=object)
    for fl in np.unique(flakes):
        te = flakes == fl; tr = ~te
        if model == 'physics_LR' or model == 'physics+positions_LR' or model == 'config_only_LR':
            A = Feat if model != 'config_only_LR' else config
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
            clf.fit(A[tr], yi[tr], logisticregression__sample_weight=weights(y[tr], flakes[tr])); p = clf.predict(A[te])
        elif model.startswith('PCA10_LR'):
            clf = make_pipeline(PCA(10, random_state=0), StandardScaler(), LogisticRegression(max_iter=2000))
            clf.fit(Xs[tr], yi[tr], logisticregression__sample_weight=weights(y[tr], flakes[tr])); p = clf.predict(Xs[te])
        else:  # CNN variants (shift augmentation unless 'noshift' in name): majority vote over seeds per spectrum
            votes = []
            for sd in seeds:
                net = train_cnn(Xs[tr], yi[tr], weights(y[tr], flakes[tr]), len(classes), step, sd, shift=shift)
                votes.append(predict(net, Xs[te]))
            V = np.array(votes); p = np.array([np.bincount(c, minlength=len(classes)).argmax() for c in V.T])
        pred[te] = np.array(classes)[p]
    return pred

def run(exp, quick=False):
    res = 'high' if exp.startswith('E1') else 'low'
    X, w, F = load(res); idx, y, flakes = select(exp, F); step = float(np.median(np.diff(w)))
    if res == 'high':  # 1 -> 2 cm-1 sampling (still 3x finer than the coarse-grid data) to halve CNN cost
        X = 0.5 * (X[:, :-1:2] + X[:, 1::2]); w = 0.5 * (w[:-1:2] + w[1::2]); step = float(np.median(np.diff(w)))
    Xm = preprocess(X[idx], w, mask=True); Xu = preprocess(X[idx], w, mask=False); Xnb = preprocess(X[idx], w, mask=True, baseline=False); Xg = preprocess(X[idx], w, graphene_only=True)
    Fs = F.iloc[idx]
    feats = {'physics_LR': Fs[PHYS].to_numpy(float), 'physics+positions_LR': Fs[PHYS_POS].to_numpy(float)}
    cfg = pd.get_dummies(Fs.config).to_numpy(float)
    seeds = (0,) if quick else (0, 1, 2)
    plan = [('physics_LR', None), ('physics+positions_LR', None), ('PCA10_LR', 'masked'), ('CNN_masked_shift', 'masked'),
            ('CNN_masked_noshift', 'masked'), ('CNN_unmasked_shift', 'unmasked'), ('CNN_masked_nobaseline', 'nobaseline'), ('PCA10_LR_grapheneonly', 'grapheneonly'), ('CNN_grapheneonly_shift', 'grapheneonly')]
    if res == 'high': plan.append(('config_only_LR', None))
    import os
    out, perflake, preds = [], [], {}
    if os.path.exists(O + f'{exp}_summary.csv') and os.path.exists(O + f'{exp}_perflake.csv'):   # resume
        out = pd.read_csv(O + f'{exp}_summary.csv').to_dict('records'); perflake = [pd.read_csv(O + f'{exp}_perflake.csv')]
        z = np.load(O + f'{exp}_predictions.npz', allow_pickle=True); preds = {k: z[k] for k in z.files if k not in ('idx', 'y', 'flakes')}
        done = {r['model'] for r in out}; plan = [pm for pm in plan if pm[0] not in done]
    for m, inp in plan:
        t0 = time.time(); Xs = {'unmasked': Xu, 'nobaseline': Xnb, 'grapheneonly': Xg}.get(inp, Xm)
        sd = seeds if m in ('CNN_masked_shift', 'CNN_grapheneonly_shift') else (0,)   # main CNN: 3-seed vote; ablations: 1 seed
        pred = lofo(m, Xs, feats.get(m), y, flakes, step, seeds=sd, shift=('noshift' not in m), config=cfg)
        acc, pf = flake_balanced(y, pred, flakes); pf['model'] = m; perflake.append(pf); preds[m] = pred.astype(str)
        np.savez(O + f'{exp}_predictions.npz', idx=idx, y=y, flakes=flakes, **preds)
        out.append(dict(experiment=exp, model=m, flake_balanced_acc=acc, n_spectra=len(y), n_flakes=len(np.unique(flakes)),
                        classes=json.dumps(pd.Series(flakes).groupby(y).nunique().to_dict()), seconds=round(time.time() - t0)))
        print(out[-1], flush=True)
        pd.DataFrame(out).to_csv(O + f'{exp}_summary.csv', index=False); pd.concat(perflake).to_csv(O + f'{exp}_perflake.csv', index=False)
    pd.DataFrame(out).to_csv(O + f'{exp}_summary.csv', index=False); pd.concat(perflake).to_csv(O + f'{exp}_perflake.csv', index=False)

if __name__ == '__main__':
    import os; os.makedirs(O, exist_ok=True); run(sys.argv[1], quick='--quick' in sys.argv)

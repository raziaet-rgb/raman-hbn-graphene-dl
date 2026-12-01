"""Build harmonized spectral datasets from the original exports (read-only). Expects data/file_labels.csv with columns rel,state,flake,config,res,fmt..
- fine-grid files (~0.9 cm-1/pt): resampled to 1250-2950 cm-1 at 1 cm-1
- coarse-grid files (~5-6 cm-1/pt): resampled to 1100-2950 cm-1 at 6 cm-1
Per spectrum we store raw resampled counts plus QC flags; normalization happens in the models."""
import sys, os, numpy as np, pandas as pd
ROOT = sys.argv[1]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR as OUT
L = pd.read_csv(OUT + 'file_labels.csv'); L = L[L.state != 'EXCLUDE']
AX = {'high': np.arange(1250, 2950.1, 1.0), 'low': np.arange(1100, 2950.1, 6.0)}
def load(p, fmt):
    lines = [l for l in open(p, errors='replace').read().splitlines() if l.strip()]
    w = np.array([float(v) for v in lines[0].split('\t') if v.strip()]); k = 2 if fmt == 'map' else 1
    C, I = [], []
    for l in lines[1:]:
        q = l.split('\t'); C.append([float(v) for v in q[:k]]); I.append([float(v) for v in q[k:k + len(w)]])
    C = np.array(C); I = np.array(I)
    if w[0] > w[-1]: w, I = w[::-1], I[:, ::-1]
    return w, C, I
for res, ax in AX.items():
    S, M = [], []
    for _, r in L[L.res == res].iterrows():
        w, C, I = load(os.path.join(ROOT, r.rel), r.fmt)
        assert w.min() <= ax[0] + 6 and w.max() >= ax[-1] - 6, (r.rel, w.min(), w.max())
        X = np.array([np.interp(ax, w, s) for s in I], dtype='float32')
        S.append(X)
        y_, x_ = (C[:, 0], C[:, 1]) if r.fmt == 'map' else (C[:, 0], np.full(len(C), np.nan))
        M.append(pd.DataFrame(dict(file=r.rel, state=r.state, flake=r.flake, config=r.config, fmt=r.fmt, idx=np.arange(len(X)), y=y_, x=x_)))
    X = np.concatenate(S); meta = pd.concat(M, ignore_index=True)
    np.save(OUT + f'X_{res}.npy', X); np.save(OUT + f'axis_{res}.npy', ax); meta.to_csv(OUT + f'meta_{res}.csv', index=False)
    print(res, X.shape, meta.groupby('state').flake.nunique().to_dict())

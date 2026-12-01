"""Additional deep models on the SAME leave-one-flake-out folds, inputs and training recipe as the CNN.
Models (all see the graphene window 1480-2850 cm-1, polymer band masked, baseline removed, normalised):
  MLP   - fully connected network (multilayer perceptron)
  GRU   - recurrent network: the spectrum is read left-to-right as a sequence of short patches (bidirectional GRU)
  TRF   - small Transformer encoder: patches -> tokens + learned position embedding -> self-attention
  AE_LR - representation learning: an autoencoder is trained WITHOUT labels on the training flakes,
          then logistic regression is fitted on its 10-number code
Same recipe as the CNN: Adam 1e-3, weight decay 1e-4, batch 128, 25 epochs, flake-balanced sampling,
+-15 cm-1 shift / 10% scale / noise augmentation, 3-seed majority vote.
Usage: python more_models.py <experiment> [MLP,GRU,TRF,AE] [--quick]   (--quick: 1 seed, 5 epochs, for testing)
"""
import sys, os, json, time, numpy as np, pandas as pd, torch
from torch import nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiments as E
from analysis import boot_ci, flake_vote
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
O = E.O

class MLP(nn.Module):
    def __init__(s, L, k):
        super().__init__()
        s.f = nn.Sequential(nn.Linear(L, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
                            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, k))
    def forward(s, x): return s.f(x)

def patches(x, P):  # (B, L) -> (B, L//P, P)
    n = x.shape[1] // P; return x[:, :n * P].reshape(x.shape[0], n, P)

class GRU(nn.Module):
    def __init__(s, L, k, P=4, H=32):
        super().__init__(); s.P = P
        s.rnn = nn.GRU(P, H, batch_first=True, bidirectional=True); s.h = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * H, k))
    def forward(s, x):
        o, _ = s.rnn(patches(x, s.P)); return s.h(o.mean(1))

class TRF(nn.Module):
    def __init__(s, L, k, P=8, D=32):
        super().__init__(); s.P = P; n = L // P
        s.emb = nn.Linear(P, D); s.pos = nn.Parameter(0.02 * torch.randn(1, n, D))
        layer = nn.TransformerEncoderLayer(D, 4, 64, dropout=0.1, batch_first=True)
        s.enc = nn.TransformerEncoder(layer, 2); s.h = nn.Sequential(nn.Dropout(0.3), nn.Linear(D, k))
    def forward(s, x): return s.h(s.enc(s.emb(patches(x, s.P)) + s.pos).mean(1))

class AE(nn.Module):
    def __init__(s, L, z=10):
        super().__init__()
        s.enc = nn.Sequential(nn.Linear(L, 64), nn.ReLU(), nn.Linear(64, z))
        s.dec = nn.Sequential(nn.Linear(z, 64), nn.ReLU(), nn.Linear(64, L))
    def forward(s, x): return s.dec(s.enc(x))

def augment(xb, max_shift):
    s = np.random.randint(-max_shift, max_shift + 1); xb = torch.roll(xb, s, dims=1)
    return xb * (1 + 0.1 * torch.randn(len(xb), 1)) + 0.01 * torch.randn_like(xb)

QUICK = '--quick' in sys.argv
def train(kind, Xtr, ytr, wtr, k, step, seed, epochs=25):
    if QUICK: epochs = 5
    torch.manual_seed(seed); np.random.seed(seed); L = Xtr.shape[1]
    net = {'MLP': MLP, 'GRU': GRU, 'TRF': TRF}[kind](L, k) if kind != 'AE' else AE(L)
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    Xt = torch.tensor(Xtr); yt = torch.tensor(ytr, dtype=torch.long); wt = torch.tensor(wtr, dtype=torch.float32)
    ms = int(round(15 / step))
    for ep in range(epochs):
        net.train(); perm = torch.multinomial(wt, len(wt), replacement=True)
        for b in perm.split(128):
            if len(b) < 2: continue
            xb = augment(Xt[b], ms)
            loss = nn.functional.mse_loss(net(xb), Xt[b]) if kind == 'AE' else nn.functional.cross_entropy(net(xb), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); return net

def lofo(kind, X, y, flakes, step, seeds=(0, 1, 2)):
    if QUICK: seeds = (0,)
    classes = sorted(set(y)); yi = np.array([classes.index(v) for v in y]); pred = np.empty(len(y), dtype=object)
    for fl in np.unique(flakes):
        te = flakes == fl; tr = ~te; wtr = E.weights(y[tr], flakes[tr]); votes = []
        for sd in seeds:
            net = train(kind, X[tr], yi[tr], wtr, len(classes), step, sd)
            with torch.no_grad():
                if kind == 'AE':
                    Ztr = net.enc(torch.tensor(X[tr])).numpy(); Zte = net.enc(torch.tensor(X[te])).numpy()
                    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
                    clf.fit(Ztr, yi[tr], logisticregression__sample_weight=wtr); votes.append(clf.predict(Zte))
                else: votes.append(net(torch.tensor(X[te])).argmax(1).numpy())
        V = np.array(votes); pred[te] = np.array(classes)[[np.bincount(c, minlength=len(classes)).argmax() for c in V.T]]
    return pred

def n_params(kind, L, k=2):
    net = {'MLP': MLP, 'GRU': GRU, 'TRF': TRF}[kind](L, k) if kind != 'AE' else AE(L)
    return sum(p.numel() for p in net.parameters())

def run(exp, kinds=('MLP', 'GRU', 'TRF', 'AE')):
    res = 'high' if exp.startswith('E1') else 'low'
    X, w, F = E.load(res); idx, y, flakes = E.select(exp, F)
    if res == 'high': X = 0.5 * (X[:, :-1:2] + X[:, 1::2]); w = 0.5 * (w[:-1:2] + w[1::2])
    step = float(np.median(np.diff(w))); Xg = E.preprocess(X[idx], w, graphene_only=True)
    f = O + f'{exp}_more_summary.csv'; out = pd.read_csv(f).to_dict('records') if os.path.exists(f) else []
    pz = O + f'{exp}_more_predictions.npz'; preds = {k: v for k, v in np.load(pz, allow_pickle=True).items()} if os.path.exists(pz) else {}
    for kind in kinds:
        if any(r['model'] == kind for r in out): continue
        t0 = time.time(); pred = lofo(kind, Xg, y, flakes, step)
        acc, pf = E.flake_balanced(y, pred, flakes); lo, hi = boot_ci(pf); va, nc, nt = flake_vote(y, pred, flakes)
        preds[kind] = pred.astype(str); np.savez(pz, idx=idx, y=y, flakes=flakes, **{k: v for k, v in preds.items() if k not in ('idx', 'y', 'flakes')})
        out.append(dict(experiment=exp, model=kind, acc=acc, ci_lo=lo, ci_hi=hi, flake_vote_acc=va, flakes_correct=f"{nc}/{nt}",
                        params=n_params(kind, Xg.shape[1], len(set(y))), n_spectra=len(y), seconds=round(time.time() - t0)))
        print(out[-1], flush=True); pd.DataFrame(out).to_csv(f, index=False)

if __name__ == '__main__':
    run(sys.argv[1], tuple(sys.argv[2].split(',')) if len(sys.argv) > 2 and not sys.argv[2].startswith('--') else ('MLP', 'GRU', 'TRF', 'AE'))

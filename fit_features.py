"""Per-spectrum Lorentzian fits (G, 2D, and the 1320-1410 cm-1 band = graphene D and/or hBN E2g) + QC flags.
hBN is identified by the band position RELATIVE to G (calibration-safe): graphene D sits ~240 cm-1 below G,
hBN E2g ~220 cm-1 below G (1366 vs 1585 cm-1 at 532 nm)."""
import sys, numpy as np, pandas as pd
from scipy.optimize import curve_fit
from multiprocessing import Pool
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_DIR as OUT
def lor(x, b, s, a, c, g): return b + s*(x-c) + a/(1+4*((x-c)/g)**2)
def fit(x, z, lo, hi, gmax):
    b = np.median(np.r_[z[:3], z[-3:]]); a = max(z.max()-b, 1.0); c0 = x[np.argmax(z)]
    try:
        p, cv = curve_fit(lor, x, z, p0=[b, 0, a, c0, 20], bounds=([-np.inf, -np.inf, 0, lo, 3], [np.inf, np.inf, np.inf, hi, gmax]), maxfev=3000)
        return p[2], p[3], p[4]
    except Exception: return np.nan, np.nan, np.nan
def one(args):
    w, s = args; s = s.astype(float); out = {}
    q = (w >= 1800) & (w <= 2200); out['noise'] = max(np.median(np.abs(np.diff(s[q]))) / (0.6745*np.sqrt(2)) * np.sqrt(max(1, np.median(np.diff(w))/1.0) if False else 1), 1e-6)
    for name, lo, hi, gmax in [('G', 1540, 1640, 80), ('2D', 2620, 2760, 120), ('B', 1320, 1410, 60)]:
        m = (w >= lo-20) & (w <= hi+20); a, c, g = fit(w[m], s[m], lo, hi, gmax)
        out[f'{name}_amp'], out[f'{name}_pos'], out[f'{name}_fwhm'] = a, c, g
    return out
if __name__ == '__main__':
    for res in ['high', 'low']:
        X = np.load(OUT + f'X_{res}.npy'); w = np.load(OUT + f'axis_{res}.npy'); meta = pd.read_csv(OUT + f'meta_{res}.csv')
        with Pool(2) as P: F = pd.DataFrame(P.map(one, [(w, s) for s in X], chunksize=200))
        F['G_snr'] = F.G_amp/F.noise; F['2D_snr'] = F['2D_amp']/F.noise; F['B_snr'] = F.B_amp/F.noise
        F['graphene_ok'] = (F.G_snr > 5) & (F['2D_snr'] > 5) & F.G_fwhm.between(5, 79) & F['2D_fwhm'].between(10, 119)
        F['B_minus_G'] = F.B_pos - F.G_pos
        F['hbn_present'] = (F.B_snr > 5) & (F.B_minus_G > -232) & (F.B_minus_G < -200) & (F.B_fwhm < 40)
        F['I2D_IG'] = F['2D_amp']/F.G_amp; F['A2D_AG'] = F['2D_amp']*F['2D_fwhm']/(F.G_amp*F.G_fwhm); F['w2D_minus_wG'] = F['2D_pos'] - F.G_pos
        F['likely_multilayer'] = F['2D_fwhm'] > 45
        F = pd.concat([meta, F], axis=1); F.to_csv(OUT + f'features_{res}.csv', index=False)
        print(res, len(F), 'graphene_ok', F.graphene_ok.mean().round(3))
        print(F.groupby('state').agg(n=('state', 'size'), ok=('graphene_ok', 'mean'), hbn=('hbn_present', 'mean'), multi=('likely_multilayer', 'mean')).round(3).to_string())

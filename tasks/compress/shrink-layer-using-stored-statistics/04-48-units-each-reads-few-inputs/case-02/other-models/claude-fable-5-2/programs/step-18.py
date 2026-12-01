# WHY: analyze pooled EXECUTE results only (candidate vs source outputs returned by passes 1-10): pooled relative error, comparison with the analytic prediction, simple standard errors. No network is run here.
import numpy as np, glob
A = {k: np.array(W[k]) for k in W}
be2 = A['be2']; gate = float(A['gate'][0])
st = np.load('/work/stats.npz'); Avec = st['Avec']; lam = st['lam']
A12 = Avec[:, :12]
Ys, Yc = [], []
files = sorted(glob.glob('/work/pass_*.npz'), key=lambda s: int(s.split('_')[-1].split('.')[0]))
for f in files:
    z = np.load(f); Ys.append(z['source__outputs']); Yc.append(z['answer__outputs'])
Ys = np.vstack(Ys); Yc = np.vstack(Yc); n = len(Ys)
print("passes:", len(files), " n inputs:", n)
print("max |y' - [A A^T (y - be2) + be2]| :", np.abs(Yc - ((Ys - be2)@A12@A12.T + be2)).max())
num_i = ((Yc-Ys)**2).sum(1)
den_i_s = ((Ys - Ys.mean(0))**2).sum(1)
den_i_a = ((Ys - be2)**2).sum(1)
print(f"pooled rel. error: sample-mean denominator {num_i.sum()/den_i_s.sum():.5f}; analytic-mean denominator {num_i.sum()/den_i_a.sum():.5f}; predicted population {lam[12:].sum()/lam.sum():.5f}; gate {gate}")
print(f"per-input numerator: mean {num_i.mean():.3f} +- {num_i.std(ddof=1)/np.sqrt(n):.3f} (predicted {lam[12:].sum():.3f})")
print(f"per-input denominator (analytic mean): mean {den_i_a.mean():.2f} +- {den_i_a.std(ddof=1)/np.sqrt(n):.2f} (predicted {lam.sum():.2f})")
# delta-method standard error of the ratio
rhat = num_i.sum()/den_i_a.sum()
lin = (num_i - rhat*den_i_a)/den_i_a.mean()
print(f"ratio {rhat:.5f} +- {lin.std(ddof=1)/np.sqrt(n):.5f} (delta-method s.e. on {n} inputs)")
# empirical output variance along the designed principal directions vs predicted eigenvalues
proj = (Ys - be2)@Avec
print("empirical mean-square of y along first 14 designed principal directions:", (proj**2).mean(0)[:14].round(3))
print("predicted eigenvalues:                                                 ", lam[:14].round(3))
print("output mean check: max |mean(y) - be2| =", np.abs(Ys.mean(0)-be2).max(), " typical s.e.:", (Ys.std(0,ddof=1)/np.sqrt(n)).mean())

# WHY: analyze EXECUTE results only (compare candidate vs source outputs returned by the pass; check the designed projection identity on the returned outputs). No network is run here.
import numpy as np, glob
A = {k: np.array(W[k]) for k in W}
be2 = A['be2']; gate = float(A['gate'][0])
st = np.load('/work/stats.npz'); Avec = st['Avec']; lam = st['lam']
A12 = Avec[:, :12]
Ys, Yc = [], []
for f in sorted(glob.glob('/work/pass_*.npz'), key=lambda s: int(s.split('_')[-1].split('.')[0])):
    z = np.load(f)
    print(f, list(z.keys()))
    Ys.append(z['source__outputs']); Yc.append(z['answer__outputs'])
Ys = np.vstack(Ys); Yc = np.vstack(Yc)
print("n inputs:", len(Ys))
ident = (Ys - be2)@A12@A12.T + be2
print("max |y' - [A A^T (y - be2) + be2]| :", np.abs(Yc - ident).max())
num = ((Yc-Ys)**2).sum()
den_s = ((Ys - Ys.mean(0))**2).sum()
den_a = ((Ys - be2)**2).sum()
print(f"empirical rel. error on these inputs: num/den(sample mean)={num/den_s:.5f}   num/den(analytic mean be2)={num/den_a:.5f}   [predicted population value {lam[12:].sum()/lam.sum():.5f}, gate {gate}]")
print("per-input num:", ((Yc-Ys)**2).sum(1).round(3), " expected per-input num:", lam[12:].sum().round(3))
print("per-input ||y-be2||^2:", ((Ys-be2)**2).sum(1).round(2), " expected:", lam.sum().round(2))

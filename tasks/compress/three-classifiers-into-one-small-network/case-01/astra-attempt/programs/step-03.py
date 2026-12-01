# WHY: Analyze algebraic relationships between folded biases and spatial kernel sums.
import numpy as np
from scipy.optimize import lsq_linear
D = np.load("/work/source_weights.npz")
out = {}
for j in range(3):
    print("\nMEMBER",j)
    for i in range(2,7):
        w = D[f"m{j}_conv{i}_w"]
        b = D[f"m{j}_conv{i}_b"]
        a = w.sum(axis=(2,3))
        if i == 4:
            full = np.zeros((96,96))
            for g in range(4):
                full[g*24:(g+1)*24,g*24:(g+1)*24] = a[g*24:(g+1)*24]
            a = full
        r = a.sum(1)
        coeff = np.linalg.lstsq(np.column_stack([r,np.ones(len(r))]),-b,rcond=None)[0]
        base = max(float(coeff[0]),0.05)
        lam = .2 * np.mean(np.sum(a*a,axis=0))
        aug_a = np.concatenate([a, np.sqrt(lam)*np.eye(a.shape[1])])
        aug_b = np.concatenate([-b, np.full(a.shape[1],np.sqrt(lam)*base)])
        u = lsq_linear(aug_a,aug_b,bounds=(0,3*max(base,.2)),tol=1e-10).x
        residual = a @ u + b
        out[f"m{j}_offset{i-1}"] = u
        print(i, "corr(b,kernel sum)",round(float(np.corrcoef(b,r)[0,1]),3),
              "scalar cancellation",np.round(coeff,3),
              "direction quantiles",np.round(np.quantile(u,[0,.25,.5,.75,1]),3),
              "bias std/residual rms",round(float(b.std()),3),round(float(np.sqrt(np.mean(residual**2))),3))
np.savez("/work/bias_directions.npz",**out)

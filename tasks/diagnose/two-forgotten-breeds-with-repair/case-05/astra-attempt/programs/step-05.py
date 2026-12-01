# WHY: Analyze algebraic relations among folded biases and kernel sums; regressions use weight tensors only.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load("/work/original.npz"); c=np.load("/work/contractions.npz")
for k in range(1,7):
    w=z[f"conv{k}_w"].sum(axis=(2,3))
    b=z[f"conv{k}_b"]
    t=w.sum(axis=1)
    A=np.stack([np.ones(len(b)),-t],axis=1)
    fit=np.linalg.lstsq(A,b,rcond=None)[0]
    r=b-A@fit
    print("conv",k,"bias vs common input-mean fit [offset, mean]",np.round(fit,4),
          "corr",round(float(np.corrcoef(b,t)[0,1]),4),
          "residual std",round(float(r.std()),4),
          "kernel-sum std",round(float(t.std()),4))
    if k in [5,6]:
        D=c["E"].sum(axis=2) if k==5 else c["D"]
        print("class residual projections",np.round(D@r,3))
        print("normalized",np.round(D@r/np.linalg.norm(D,axis=1),3))
        # Ridge prior toward a common nonnegative channel mean.
        mu=max(fit[1],0)
        wc=w-w.mean(axis=0); bc=b-b.mean()
        for lam in [0.01,0.1,1,10,100]:
            delta=np.linalg.solve(wc.T@wc+lam*np.eye(w.shape[1]),-wc.T@(bc+wc@np.full(w.shape[1],mu)))
            means=mu+delta
            offset=np.mean(b+w@means)
            r=b+w@means-offset
            print("ridge",lam,"mean range",np.round(np.quantile(means,[0,.5,1]),3),
                  "residstd",round(float(r.std()),4),"class",np.round(D@r/np.linalg.norm(D,axis=1),3))

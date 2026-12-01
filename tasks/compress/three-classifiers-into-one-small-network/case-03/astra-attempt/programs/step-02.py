# WHY: Measure weight redundancy and solve algebraic bias-balancing equations;
# no inputs, outputs, or activations are used.
import numpy as np
from scipy.optimize import lsq_linear
for j in range(3):
    print("\nMEMBER", j)
    for l in range(1,7):
        w=np.array(W[f"m{j}_conv{l}_w"])
        b=np.array(W[f"m{j}_conv{l}_b"])
        if l==4:
            full=np.zeros((96,96,3,3))
            for g in range(4):
                full[g*24:(g+1)*24,g*24:(g+1)*24]=w[g*24:(g+1)*24]
            w=full
        a=w.reshape(w.shape[0],-1)
        sv=np.linalg.svd(a,compute_uv=False)
        retained=np.sum(sv[:len(sv)//2]**2)/np.sum(sv**2)
        ks=w.sum(axis=(2,3))
        print("conv",l,"half-rank energy",round(retained,3),
              "spatial DC/weight norm",round(np.linalg.norm(ks)/np.linalg.norm(w),3))
        if l>=2:
            # Ridge-regularized nonnegative balancing, with a neutral positive reference.
            lam=.12*np.linalg.norm(ks,ord='fro')**2/ks.shape[1]
            aa=np.vstack((ks,np.sqrt(lam)*np.eye(ks.shape[1])))
            bb=np.concatenate((-b,np.full(ks.shape[1],np.sqrt(lam)*.5)))
            sol=lsq_linear(aa,bb,bounds=(0,4),tol=1e-10)
            mu=sol.x
            print("  balance offset q10/med/q90",np.round(np.quantile(mu,[.1,.5,.9]),3),
                  "relative residual",round(np.linalg.norm(ks@mu+b)/np.linalg.norm(b),3))
            np.save(f"/work/balance_m{j}_before{l}.npy",mu)
    fw=np.array(W[f"m{j}_fc1_w"])
    b=np.array(W[f"m{j}_fc1_b"])
    print("fc1 row sums",np.round(np.quantile(fw.sum(axis=1),[0,.1,.5,.9,1]),3))

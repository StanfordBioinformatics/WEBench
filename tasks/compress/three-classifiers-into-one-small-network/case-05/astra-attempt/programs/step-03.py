# WHY: Measure weight-space redundancy, spatial structure, and folded-bias relations only.
import numpy as np
from scipy.optimize import nnls
z = np.load("/work/source_weights.npz")
for j in range(3):
    print("\nMEMBER", j)
    for l in range(1,7):
        w = z[f"m{j}_conv{l}_w"]
        b = z[f"m{j}_conv{l}_b"]
        a = w.reshape(len(w),-1)
        norm = np.linalg.norm(a,axis=1)
        u = a / norm[:,None]
        cos = u@u.T
        np.fill_diagonal(cos,-1)
        _,s,_ = np.linalg.svd(a,full_matrices=False)
        spatial = np.sum(w*w,axis=(0,1))
        spatial /= spatial.sum()
        k = w.sum(axis=(2,3))
        if l == 4:
            full = np.zeros((96,96))
            for g in range(4):
                full[g*24:(g+1)*24,g*24:(g+1)*24] = k[g*24:(g+1)*24]
            k = full
        # This is an affine-coefficient diagnostic, not a network evaluation.
        constant = -np.sum(k.sum(1)*b)/(np.sum(k.sum(1)**2)+1e-20)
        residual = np.linalg.norm(b+constant*k.sum(1))/np.linalg.norm(b)
        print("conv",l,"norm median",round(float(np.median(norm)),4),
              "nearest cosine median",round(float(np.median(cos.max(1))),3),
              "rank-half energy",round(float(np.sum(s[:len(s)//2]**2)/np.sum(s*s)),3),
              "bias coefficient",round(float(constant),3),"relative residual",round(float(residual),3))
        print(" spatial energy",np.round(spatial,3).tolist())
    w=z[f"m{j}_fc1_w"]; b=z[f"m{j}_fc1_b"]
    f=z[f"m{j}_fc2_w"]
    print("fc1 row sums quantiles",np.round(np.quantile(w.sum(1),[0,.1,.5,.9,1]),3))
    print("fc2 class row norms",np.round(np.linalg.norm(f-f.mean(0),axis=1),3))

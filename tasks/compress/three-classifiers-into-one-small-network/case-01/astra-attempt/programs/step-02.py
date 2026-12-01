# WHY: Measure weight redundancy, sign structure, and residual strength for an algebraic compression design.
import numpy as np
from scipy.optimize import linear_sum_assignment
D = np.load("/work/source_weights.npz")
for j in range(3):
    print("\nMEMBER", j)
    for i in range(1,7):
        w = D[f"m{j}_conv{i}_w"]
        b = D[f"m{j}_conv{i}_b"]
        z = w.reshape(w.shape[0],-1)
        norms = np.linalg.norm(z,axis=1)
        zn = z / norms[:,None]
        gram = zn @ zn.T
        np.fill_diagonal(gram,-1)
        s = np.linalg.svd(z,compute_uv=False)
        half = max(1,len(s)//2)
        print("conv",i,"norm quantiles",np.round(np.quantile(norms,[0,.25,.5,.75,1]),3),
              "nearest cosine",np.round(np.quantile(gram.max(1),[0,.5,1]),3),
              "half-rank energy",round(float((s[:half]**2).sum()/(s**2).sum()),3),
              "bias/norm",np.round(np.quantile(b/norms,[0,.25,.5,.75,1]),3))
        if i >= 4:
            rowsums = z.sum(1)
            print("  row sum quantiles",np.round(np.quantile(rowsums,[0,.25,.5,.75,1]),3))
    a = D[f"m{j}_fc1_w"]
    b = D[f"m{j}_fc1_b"]
    f = D[f"m{j}_fc2_w"]
    print("fc1 row sums",np.round(np.quantile(a.sum(1),[0,.1,.25,.5,.75,.9,1]),3))
    print("fc1 bias",np.round(np.quantile(b,[0,.25,.5,.75,1]),3))
    print("fc2 class-centered column norm",np.round(np.quantile(np.linalg.norm(f-f.mean(0),axis=0),[0,.25,.5,.75,1]),3))
    print("fc2 row norm",np.round(np.linalg.norm(f,axis=1),3))
    print("fc2 mean",np.round(f.mean(1),4))
    print("fc2 bias",np.round(D[f"m{j}_fc2_b"],4))
print("\nFIRST-LAYER CROSS-MEMBER MATCHING")
for j in range(3):
    for k in range(j+1,3):
        a = D[f"m{j}_conv1_w"].reshape(32,-1)
        b = D[f"m{k}_conv1_w"].reshape(32,-1)
        a /= np.linalg.norm(a,axis=1)[:,None]
        b /= np.linalg.norm(b,axis=1)[:,None]
        g = a @ b.T
        r,c = linear_sum_assignment(-g)
        print(j,k,"assignment cosine",np.round(np.quantile(g[r,c],[0,.25,.5,.75,1]),3))

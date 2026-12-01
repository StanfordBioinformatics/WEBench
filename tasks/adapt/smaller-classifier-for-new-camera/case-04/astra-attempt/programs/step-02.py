# WHY: Measure weight-only ranks, channel similarities, and spatial coherence; no network is evaluated.
import numpy as np
S = np.load("/work/source_weights.npz")
for n in range(1,7):
    w = S[f"conv{n}_w"]
    b = S[f"conv{n}_b"]
    m = w.reshape(len(w),-1)
    norms = np.linalg.norm(m,axis=1)
    u,s,v = np.linalg.svd(m,full_matrices=False)
    gram = (m @ m.T) / np.outer(norms,norms)
    np.fill_diagonal(gram,-1)
    dc = w.sum((2,3))
    dcfrac = np.linalg.norm(dc)**2 / (w.shape[2]*w.shape[3]*np.linalg.norm(w)**2)
    print("conv",n,"norm range", np.round(np.quantile(norms,[0,.25,.5,.75,1]),3),
          "DC fraction",round(dcfrac,3))
    print(" rank energy",[(k,round(float((s[:k]**2).sum()/(s**2).sum()),3))
                          for k in [8,16,32,64] if k<=len(s)],
          "nearest cosine quantiles",np.round(np.quantile(gram.max(1),[0,.25,.5,.75,1]),3))
    print("bias/norm quantiles",np.round(np.quantile(b/norms,[0,.25,.5,.75,1]),3))
    if n==1:
        print("conv1 color sums:\n",np.round(dc,2))
        print("conv1 biases",np.round(b,2))
for k in ["fc1_w","fc2_w"]:
    a=S[k]
    s=np.linalg.svd(a,compute_uv=False)
    print(k,"singular values",np.round(s[:16],3))
print("fc1 positive weights fraction",float((S["fc1_w"]>0).mean()))
print("fc2 row sums",S["fc2_w"].sum(1))
print("fc2 bias",S["fc2_b"])

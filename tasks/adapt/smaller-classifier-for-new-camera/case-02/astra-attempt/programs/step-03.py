# WHY: Measure weight-space redundancy and spatial structure, not network behavior.
import numpy as np
S = np.load("/work/source_weights.npz")
for n in range(1,7):
    w = S[f"conv{n}_w"]
    b = S[f"conv{n}_b"]
    a = w.reshape(len(w),-1)
    sv = np.linalg.svd(a,compute_uv=False)
    cs = np.cumsum(sv**2)/np.sum(sv**2)
    norm = np.linalg.norm(a,axis=1)
    cor = a@a.T / np.outer(norm,norm)
    np.fill_diagonal(cor,-1)
    dc = w.sum(axis=(-2,-1))
    sd = np.linalg.svd(dc,compute_uv=False)
    print("\nconv",n,"row norms",np.round(np.quantile(norm,[0,.25,.5,.75,1]),3))
    print("bias",np.round(b,3))
    print("energy ranks",[(r,round(float(cs[min(r,len(cs))-1]),3)) for r in (4,8,16,32,64)])
    print("nearest correlation quantiles",np.round(np.quantile(cor.max(1),[0,.25,.5,.75,1]),3))
    print("DC energy share",float(np.sum(dc**2)/(w.shape[-2]*w.shape[-1]*np.sum(w*w))))
    print("DC spectrum",np.round(sd[:16],3))
    print("spatial energy",np.round(np.sum(w*w,axis=(0,1)),3))
for key in ("fc1_w","fc2_w"):
    a=S[key]
    sv=np.linalg.svd(a,compute_uv=False)
    print(key,"singular values",np.round(sv[:32],3))
    print("row sums",np.round(a.sum(1),3))
print("fc2 bias",S["fc2_b"])
print("fc1 b",np.round(S["fc1_b"],3))

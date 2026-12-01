# WHY: Quantify algebraic compression opportunities using only supplied weights.
import numpy as np
from scipy.linalg import svdvals
z = np.load("/work/source_weights.npz")

def energy(s, ranks):
    e = np.cumsum(s*s) / np.sum(s*s)
    return {r: round(float(e[min(r,len(e))-1]),4) for r in ranks}

for k in range(1,7):
    w, b = z[f"conv{k}_w"], z[f"conv{k}_b"]
    mat = w.reshape(w.shape[0], -1)
    s = svdvals(mat)
    norm = np.linalg.norm(mat,axis=1)
    corr = (mat @ mat.T) / (norm[:,None]*norm[None,:]+1e-30)
    np.fill_diagonal(corr,-1)
    spatial = []
    for i in range(w.shape[1]):
        si = svdvals(w[:,i].reshape(w.shape[0],-1))
        spatial.append((si[0]**2,np.sum(si**2)))
    spatial = np.array(spatial)
    print("conv",k,"channel SVD",energy(s,[8,16,32,48,64,96]))
    print("  max-positive-correlations quantiles",np.round(np.quantile(corr.max(1),[0,.25,.5,.75,1]),3))
    print("  depthwise rank1 energy",float(spatial[:,0].sum()/spatial[:,1].sum()))
    print("  bias quantiles",np.round(np.quantile(b,[0,.1,.25,.5,.75,.9,1]),3),
          "filter norm quantiles",np.round(np.quantile(norm,[0,.25,.5,.75,1]),3))
    print("  spatial norm map",np.round(np.linalg.norm(w,axis=(0,1)),3))
h=z["fc1_w"]
print("head row-sum quantiles",np.round(np.quantile(h.sum(1),[0,.1,.25,.5,.75,.9,1]),3))
print("head row positive fractions",np.round(np.quantile((h>0).mean(1),[0,.1,.25,.5,.75,.9,1]),3))
print("head SVD",energy(svdvals(h),[8,16,32,48,64,96]))
print("attn quantiles",np.round(np.quantile(z["attn_q"],[0,.1,.25,.5,.75,.9,1]),3))
print("fc2 bias",z["fc2_b"])

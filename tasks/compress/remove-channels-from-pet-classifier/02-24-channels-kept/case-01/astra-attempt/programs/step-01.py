# WHY: Inspect supplied weights and weight-only spectra/correlations to guide an algebraic compression.
import numpy as np
from scipy.linalg import svdvals
print(type(W))
print(list(W.keys()))
for l in range(1,7):
    w=np.asarray(W[f"conv{l}_w"],dtype=np.float64)
    b=np.asarray(W[f"conv{l}_b"],dtype=np.float64)
    gam=np.asarray(W[f"bn{l}_gamma"],dtype=np.float64)
    beta=np.asarray(W[f"bn{l}_beta"],dtype=np.float64)
    mean=np.asarray(W[f"bn{l}_mean"],dtype=np.float64)
    var=np.asarray(W[f"bn{l}_var"],dtype=np.float64)
    scale=gam/np.sqrt(var+1e-5)
    fw=w*scale.reshape(-1,1,1,1)
    fb=(b-mean)*scale+beta
    m=fw.reshape(len(w),-1)
    ss=svdvals(m)
    cor=m@m.T/np.outer(np.linalg.norm(m,axis=1),np.linalg.norm(m,axis=1))
    np.fill_diagonal(cor,-1)
    print("layer",l,"w range",w.min(),w.max(),"folded b",np.quantile(fb,[0,.1,.5,.9,1]))
    print("scale",np.quantile(scale,[0,.1,.5,.9,1]),"norm",np.quantile(np.linalg.norm(m,axis=1),[0,.1,.5,.9,1]))
    print("singular",np.round(ss[:30],4),"tail",ss[-5:])
    print("nearest corr",np.quantile(cor.max(axis=1),[0,.1,.5,.9,1]))
print("fc1 sv",svdvals(W['fc1_w']))
print("fc1 b",np.quantile(W['fc1_b'],[0,.1,.5,.9,1]))
np.savez("/work/source_weights.npz",**{k:np.asarray(v) for k,v in W.items()})

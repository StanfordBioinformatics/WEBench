# WHY: Inspect weight-only structure to identify a compression mechanism.
import numpy as np
from scipy.linalg import svdvals
print("Keys:", list(W.keys()))
for l in range(1,7):
    w=np.asarray(W[f"conv{l}_w"],dtype=np.float64)
    ga=np.asarray(W[f"bn{l}_gamma"],dtype=np.float64)
    be=np.asarray(W[f"bn{l}_beta"],dtype=np.float64)
    va=np.asarray(W[f"bn{l}_var"],dtype=np.float64)
    me=np.asarray(W[f"bn{l}_mean"],dtype=np.float64)
    b=np.asarray(W[f"conv{l}_b"],dtype=np.float64)
    sc=ga/np.sqrt(va+1e-5)
    fw=w*sc.reshape(-1,1,1,1)
    fb=be+sc*(b-me)
    print(l,"w norm",np.linalg.norm(w),"folded norm",np.linalg.norm(fw),
          "gamma range", (ga.min(),ga.max()),"beta",np.round(np.quantile(be,[0,.25,.5,.75,1]),3),
          "folded bias",np.round(np.quantile(fb,[0,.25,.5,.75,1]),3))
    if l==6:
        A=fw.reshape(128,-1)
        C=np.concatenate([A,fb[:,None]],axis=1)
        np.savez("/work/weights_analysis.npz",A=A,b=fb,F=np.array(W["fc1_w"],dtype=np.float64),c=np.array(W["fc1_b"],dtype=np.float64),
                 H=np.array(W["fc2_w"],dtype=np.float64),d=np.array(W["fc2_b"],dtype=np.float64))
        for name,M in [("conv6",A),("conv6 affine",C),("fc1",np.asarray(W["fc1_w"])),("fc2",np.asarray(W["fc2_w"]))]:
            s=svdvals(M)
            print(name,"sv",np.round(s[:40],5))
            print(name,"energy at k",[(k,float(np.sum(s[:k]**2)/np.sum(s**2))) for k in [8,12,16,24,32] if k<len(s)])
        N=C/np.linalg.norm(C,axis=1,keepdims=True)
        corr=N@N.T
        np.fill_diagonal(corr,-np.inf)
        print("nearest affine cosine quantiles",np.quantile(corr.max(axis=1),[0,.1,.25,.5,.75,.9,1]))

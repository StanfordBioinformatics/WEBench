# WHY: Measure kernel redundancy and classifier geometry using weights only; no network is evaluated.
import numpy as np
from scipy.linalg import svdvals
z=np.load("/work/source_weights.npz")
np.set_printoptions(precision=3, suppress=True, linewidth=160)
print("shared",z["share_t1"],z["share_t2"])
for pre,ns in [("t1_conv",range(1,7)),("t2_b",range(1,5))]:
    for i in ns:
        w=z[f"{pre}{i}_w"]; b=z[f"{pre}{i}_b"]
        v=w.reshape(len(w),-1)
        n=np.linalg.norm(v,axis=1)
        vn=v/(n[:,None]+1e-12)
        cs=vn@vn.T; np.fill_diagonal(cs,-1)
        s=svdvals(v)
        energy=np.cumsum(s*s)/np.sum(s*s)
        print(pre,i,"norm quantiles",np.quantile(n,[0,.25,.5,.75,1]),
              "best cosine",np.quantile(cs.max(1),[0,.25,.5,.75,1]),
              "rank90/95",np.searchsorted(energy,[.9,.95])+1)
        if i==1:
            print("bias/norm",b/n)
            print("dc",w.sum((2,3)))
w=z["t2_b4_w"].sum((2,3))+np.eye(96)
s=svdvals(w)
print("T2 DC residual rank energies",[(r,float(np.sum(s[:r]**2)/np.sum(s*s))) for r in [8,16,24,32,48]])
f=z["t2_fc_w"]; fm,fx=f[:,:96],f[:,96:]
print("T2 head mean/max norms",np.linalg.norm(fm),np.linalg.norm(fx))
print("head corresponding-row cosine",np.sum(fm*fx,1)/(np.linalg.norm(fm,axis=1)*np.linalg.norm(fx,axis=1)))
print("T2 head row cosines",np.corrcoef(f))
print("head biases",z["t2_fc_b"])
print("T1 head row cosines",np.corrcoef(z["t1_fc2_w"]))

# WHY: Measure tensor redundancy, kernel structure, and readout geometry to guide analytic compression.
import numpy as np
from scipy.linalg import svdvals
w=np.load("/work/source_weights.npz")
for name in ["t1_conv1_w","t1_conv2_w","t1_conv3_w","t1_conv5_w","t1_conv6_w",
             "t2_b1_w","t2_b2_w","t2_b3_w","t2_b4_w"]:
    a=w[name]; m=a.reshape(len(a),-1)
    s=svdvals(m)
    energy=np.cumsum(s*s)/np.sum(s*s)
    n=np.linalg.norm(m,axis=1)
    cs=m@m.T/(n[:,None]*n[None,:]+1e-20)
    np.fill_diagonal(cs,-1)
    print(name,"ranks",[(r,round(float(energy[min(r,len(s))-1]),3)) for r in [8,16,24,32,48]])
    print("nearest cosine",np.round(np.quantile(cs.max(1),[0,.25,.5,.75,1]),3),
          "norm quantiles",np.round(np.quantile(n,[0,.25,.5,.75,1]),3))
    print("kernel mean",np.round(a.mean((0,1)),4))
f=w["t2_fc_w"]
print("fc means/max norms",np.linalg.norm(f[:,:96],axis=1),np.linalg.norm(f[:,96:],axis=1))
print("fc mean-max cosine",np.sum(f[:,:96]*f[:,96:],axis=1)/(np.linalg.norm(f[:,:96],axis=1)*np.linalg.norm(f[:,96:],axis=1)))
print("fc class cosine",np.round(np.corrcoef(f),2))
for l in range(1,5):
    a=w[f"t2_b{l}_w"]
    b=w[f"t2_b{l}_b"]
    s=a.sum((1,2,3))
    print("T2 layer",l,"bias",np.round(b,2))
    print("row sums",np.round(s,2),"bias-row correlation",np.corrcoef(b,s)[0,1])

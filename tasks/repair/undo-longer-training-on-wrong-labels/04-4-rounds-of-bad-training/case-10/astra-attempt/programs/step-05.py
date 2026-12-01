# WHY: Measure recipient-versus-donor weight contrasts and their shared component; no network evaluation.
import numpy as np
from scipy.stats import spearmanr
z=np.load("/work/source_weights.npz")
A=z["fc1_w"]; B=z["fc2_w"]; b=z["fc1_b"]; c=z["fc2_b"]
D=np.vstack([B[1]-B[[0,4,7]].mean(0),B[9]-B[[5,6,11]].mean(0)])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("group contrasts: mean/std",D.mean(1),D.std(1),"bias",[c[1]-c[[0,4,7]].mean(),c[9]-c[[5,6,11]].mean()])
print("contrast correlation",np.corrcoef(D))
features=np.vstack([np.ones(128),A.sum(1),b,np.linalg.norm(A,axis=1),np.maximum(A.sum(1),0)])
coef=np.linalg.lstsq(features.T,D.T,rcond=None)[0]
print("weight-only coefficients for [1, fc1 rowsum, bias, rownorm, positive rowsum]\n",coef)
print("residual std",np.std(D-coef.T@features,axis=1))
print("contrast quantiles",np.quantile(D,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print("positive fractions",(D>0).mean(1), "both",np.all(D>0,axis=0).mean())
print("largest common contrasts, unit, D0,D1, fc1sum")
for i in np.argsort(D.mean(0))[-25:]:
    print(i,D[:,i],A[i].sum())
print("trunk terminal norms correlations with head column metrics")
C6=z["conv6_w"].reshape(128,-1)
F=np.vstack([np.linalg.norm(C6,axis=1),z["conv6_b"],z["attn_q"],A.mean(0),np.linalg.norm(A,axis=0)])
print(np.corrcoef(F))
for vname,v in [("ones",np.ones(128)),("conv6norm",np.linalg.norm(C6,axis=1)),("attention",z["attn_q"])]:
    d=A@v
    print(vname,"D correlations",np.corrcoef(np.vstack([D,d]))[:2,2],"fc1 direction sd",d.std())
print("donor pair weight contrasts: mean,norm,and rowsum correlation")
for g in [[0,4,7],[5,6,11],[2,3,8,10]]:
    for i in range(len(g)):
        for j in range(i):
            v=B[g[i]]-B[g[j]]
            print(g[i],g[j],v.mean(),np.linalg.norm(v),np.corrcoef(v,A.sum(1))[0,1])

# WHY: Estimate coordinate-dependent update strength from learned weight energy and inspect weight-distribution shifts.
import numpy as np
from scipy.stats import skew
d=np.load("/work/head_original.npz")
A,b,B,c=[d[k] for k in ["A","b","B","c"]]
Ar=A-A.mean(1,keepdims=True)
u,s,vt=np.linalg.svd(Ar,full_matrices=False)
energy=(u[:,:8]**2)@np.maximum(s[:8]**2-0.65,0)
D=np.stack([B[4]-B[[5,9,11]].mean(0),B[8]-B[[2,7,10]].mean(0)])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("learned energy percentiles",np.percentile(energy,[0,10,25,50,75,90,100]))
print("contrast correlations: D1,D2,Amean,energy,Bnorm")
print(np.corrcoef(np.vstack([D,A.mean(1),energy,np.linalg.norm(B,axis=0)])))
for ix in np.array_split(np.argsort(energy),8):
    print("energy",energy[ix].mean(),"Amean",A[ix].mean(),"contrast",D[:,ix].mean(1),
          "B means u,t,s",B[[0,1,3,6]][:,ix].mean(),B[[4,8]][:,ix].mean(),B[[2,5,7,9,10,11]][:,ix].mean())
print("row-quantile mean differences at percentiles")
for q in [10,20,30,40,50,60,70,80,90,95]:
    z=np.percentile(B,q,axis=1)
    print(q,"U",z[[0,1,3,6]].mean(),"T-U",z[[4,8]].mean()-z[[0,1,3,6]].mean(),
          "S-U",z[[2,5,7,9,10,11]].mean()-z[[0,1,3,6]].mean())
# Regress coordinate-wise first-layer means on energy and the full output weight geometry.
X=np.column_stack([np.ones(128),energy,(B-B.mean(0)).T])
coef=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
print("Amean regression intercept,energy,classcoeffs",coef)
print("residual std",np.std(A.mean(1)-X@coef))
for group in [[4,5,9,11],[8,2,7,10]]:
    q=coef[2:][group]; print("group regression contrast",q-q.mean())
np.savez("/work/energy.npz",energy=energy,u=u,s=s)

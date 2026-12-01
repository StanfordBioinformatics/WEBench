# WHY: Estimate drift allocation and robust outliers using only supplied head-weight moments.
import numpy as np
from scipy.stats import median_abs_deviation
z=np.load("/work/source_weights.npz"); r=np.load("/work/drift_analysis.npz")
A=z["fc1_w"]; B=z["fc2_w"]; c=z["fc2_b"]
don=np.array([0,4,7,5,6,11]); rec=np.array([1,9]); good=np.array([2,3,8,10])
m=A.sum(1); mc=m-m.mean()
slopes=B@mc/(mc@mc)
q=r["q"]; D=np.vstack([B[1]-B[[0,4,7]].mean(0),B[9]-B[[5,6,11]].mean(0)])
slopeq=q@mc/(mc@mc)
t_d=(slopes[good].mean()-slopes[don].mean())/slopeq
t_r=1-(slopes[rec].mean()-slopes[good].mean())/slopeq
t=(6*t_d+2*t_r)/8
print("row slopes",slopes)
print("allocation from donors, recipients, weighted",t_d,t_r,t)
res=D.mean(0)-q
sig=median_abs_deviation(res,scale="normal")
print("common residual robust scale",sig)
print("outliers > 3 robust SD",[(int(i),float(res[i]),float(q[i])) for i in np.flatnonzero(abs(res-np.median(res))>3*sig)])
qr=q.copy()
flag=res-np.median(res)>3*sig
qr[flag]=D.mean(0)[flag]
d=t*np.maximum(qr,0)
e=qr-d
C=B.copy(); C[don]+=d; C[rec]-=e
print("corrected row mean",C.mean(1))
print("corrected row norm",np.linalg.norm(C,axis=1))
print("corrected row slope",C@mc/(mc@mc))
cm=C.mean(0); med=np.median(cm); sd=median_abs_deviation(cm,scale="normal")
print("corrected column mean median/robust SD",med,sd)
print("column-mean outliers",[(int(i),float(cm[i])) for i in np.flatnonzero(abs(cm-med)>3*sd)])
print("unit 49, before and corrected",B[:,49],C[:,49])
print("corrected positive 90% quantiles",np.quantile(C,.9,axis=1))
U,s,Vh=np.linalg.svd(A,full_matrices=False)
for i in [49,47,29,63,33,1]:
    print("unit",i,"fc1 norm",np.linalg.norm(A[i]),"fc1 top12 energy",np.sum((U[i,:12]*s[:12])**2))
for group in [[0,1,4,7],[5,6,9,11]]:
    rr=group[1] if group[0]==0 else group[2]
    dd=[k for k in group if k!=rr]
    P=C[dd]-C[dd].mean(0)
    v=C[rr]-C[dd].mean(0)
    print("group",group,"recipient amplitude factors weight / effective",
          np.sqrt(2*np.mean(np.sum(P*P,axis=1))/np.sum(v*v)),
          np.sqrt(2*np.mean(np.sum((P@A)**2,axis=1))/np.sum((v@A)**2)))
np.savez("/work/direct_analysis.npz",q=qr,d=d,e=e,C=C,t=t,flags=flag)

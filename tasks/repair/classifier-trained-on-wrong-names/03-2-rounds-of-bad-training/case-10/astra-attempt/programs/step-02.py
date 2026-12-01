# WHY: Measure weight-only correlations and shared directions that may identify the head's relabelling drift.
import numpy as np
from scipy.stats import pearsonr
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
groups=[[0,3,6,7],[1,2,4,11],[5,8,9,10]]
dst=np.array([0,1,5]); src=np.array([2,3,4,6,7,8,9,10,11])
R=np.array([B[g[0]]-B[g[1:]].mean(0) for g in groups])
summaries={
"Amean":A.mean(1),"Anorm":np.linalg.norm(A,axis=1),"Abias":a,
"Aposfrac":(A>0).mean(1),"Bmean":B.mean(0),"Bsrcmean":B[src].mean(0),
"Bdstmean":B[dst].mean(0),"Bnorm":np.linalg.norm(B,axis=0),
"contrast":R.mean(0),
"cat":B[groups[0]].mean(0),
"bulldog":B[groups[1]].mean(0),
"small":B[groups[2]].mean(0)
}
keys=list(summaries)
print("summary quantiles")
for k,v in summaries.items():
    print(k,np.round(np.quantile(v,[0,.1,.25,.5,.75,.9,1]),4))
print("corr keys",keys)
print(np.round(np.corrcoef(np.array(list(summaries.values()))),3))
print("fc1 column mean quantiles",np.quantile(A.mean(0),[0,.1,.5,.9,1]))
print("fc1 mean shift Frobenius",np.linalg.norm(A.mean(1))*np.sqrt(128),"total",np.linalg.norm(A))
print("B per-row quantiles")
for i in range(12):
    print(i,np.round(np.quantile(B[i],[0,.1,.25,.5,.75,.9,1]),4))
u,s,v=np.linalg.svd(np.c_[A,a],full_matrices=False)
print("top fc1 left singular correlations")
for i in range(12):
    print(i,round(s[i],3), {k:round(float(u[:,i]@z/np.linalg.norm(z)),3) for k,z in summaries.items() if k not in ("Aposfrac","Anorm","Bnorm")})
print("fc1 row mean correlations B rows", np.round([np.corrcoef(A.mean(1),r)[0,1] for r in B],3))
print("fc1 bias correlations B rows", np.round([np.corrcoef(a,r)[0,1] for r in B],3))
print("mean of conv6 channel flattened kernel by head column correlations",np.corrcoef(A.mean(0),W["conv6_b"])[0,1])
print("centered fc2 Gram")
Bc=B-B.mean(0)
print(np.round(Bc@Bc.T,3))

# WHY: Analyze final-layer shared drift and cross-layer weight alignments, without evaluating inputs.
import numpy as np
d=np.load("/work/head_original.npz")
A,b,B,c=[d[k] for k in ("A","b","B","c")]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
bad=np.array([0,1,2,3,4,5,7,8,9]); good=np.array([6,10,11])
groups=[[0,3,7,6],[4,8,9,10],[1,2,5,11]]
m=B[bad].mean(0); t=B[good].mean(0)
print("bad mean column quantiles:",np.quantile(m,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("good mean column quantiles:",np.quantile(t,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("bad bias mean, good bias mean:",c[bad].mean(),c[good].mean())
features=np.stack([m,t,A.mean(1),A.std(1),b,np.linalg.norm(A,axis=1),
                   (A>0).mean(1),B[bad].std(0),B[good].std(0)])
print("feature correlations [badmean,goodmean,Amean,Astd,b,Anorm,Apositive,badstd,goodstd]:\n",np.corrcoef(features))
print("Units ordered by bad-class mean:")
for j in np.argsort(m):
    print(j, "bad/good",round(m[j],4),round(t[j],4),
          "Amean/norm/b",round(A[j].mean(),4),round(np.linalg.norm(A[j]),4),round(b[j],4),
          "B",B[:,j])
U,s,Vt=np.linalg.svd(A,full_matrices=False)
print("Bad mean in fc1 left singular basis:", (U.T@m)[:20])
print("Good mean in fc1 left singular basis:", (U.T@t)[:20])
print("B on first 12 fc1 left singular directions:\n",B@U[:,:12])
for g in groups:
    print("group",g)
    X=B[g]-B[g].mean(0)
    print("centered norms",np.linalg.norm(X,axis=1))
    print("within-group gram:\n",X@X.T)
print("B original row mean correlation with c",np.corrcoef(B.mean(1),c))

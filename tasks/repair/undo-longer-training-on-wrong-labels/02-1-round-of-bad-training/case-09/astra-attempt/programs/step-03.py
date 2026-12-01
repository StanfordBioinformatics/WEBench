# WHY: Analyze low-rank weight structure associated with the two known relabelling contrasts.
import numpy as np
from scipy.stats import skew,kurtosis
d=np.load("/work/head_original.npz")
A,b,B,c=[d[k] for k in ["A","b","B","c"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
C=np.zeros((2,12))
C[0,4]=1; C[0,[5,9,11]]=-1/3
C[1,8]=1; C[1,[2,7,10]]=-1/3
D=C@B
print("contrast row means/norms",D.mean(1),np.linalg.norm(D,axis=1))
print("contrast correlation with A row means,b",np.corrcoef(np.vstack([D,A.mean(1),b])))
Bc=B-B.mean(0)
X=np.concatenate([np.ones((128,1)),Bc.T],axis=1)
for name,y in [("A row means",A.mean(1)),("A bias",b),("A row norm",np.linalg.norm(A,axis=1))]:
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    print(name,"OLS on B",coef,"resid std",np.std(y-X@coef))
u,s,vt=np.linalg.svd(A,full_matrices=False)
print("mean-direction overlaps with A right SVD",vt[:20]@np.ones(128)/np.sqrt(128))
print("contrast-direction overlaps with A left SVD",D@u[:,:20]/np.linalg.norm(D,axis=1)[:,None])
print("B projected onto A mean-direction",B@A.mean(1))
print("B projected onto A bias",B@b)
print("fc1 rows quantiles by contrast-sum")
for ix in np.array_split(np.argsort(D.sum(0)),8):
    print("n",len(ix),"D",D[:,ix].mean(1),"Amean",A[ix].mean(),"b",b[ix].mean(),
          "Anorm",np.linalg.norm(A[ix],axis=1).mean(),"Bavg",B[:,ix].mean(1))
print("head weights moments", [(n,float(skew(v.ravel())),float(kurtosis(v.ravel()))) for n,v in [("A",A),("b",b),("B",B)]])
print("20 smallest B-column norms: i,Anorm,Amean,b,Bnorm,Bmin,Bmax")
for i in np.argsort(np.linalg.norm(B,axis=0))[:20]:
    print(i,np.linalg.norm(A[i]),A[i].mean(),b[i],np.linalg.norm(B[:,i]),B[:,i].min(),B[:,i].max())

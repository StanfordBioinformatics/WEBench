# WHY: Analyze correlations and low-rank structure of head parameters only; no network execution or behavioral fitting.
import numpy as np
w=np.load('/work/weights.npz')
A=w['fc1_w']; b=w['fc1_b']; B=w['fc2_w']; c=w['fc2_b']
u=[0,3,6,7]; s=[1,2,4,8,10,11]; t=[5,9]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
stats=np.column_stack([A.mean(1), A.std(1), b, B.mean(0), B.std(0), np.max(B,axis=0)])
print("Stats correlation [A mean,A std,b,B mean,B std,B max]")
print(np.corrcoef(stats.T))
print("corr B rows with A mean / b")
print(np.corrcoef(np.vstack([B,A.mean(1),b]))[:12,12:])
X=np.column_stack([np.ones(128),B.T])
coef=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
print("OLS A row mean onto output weights",coef)
print("residual std",np.std(A.mean(1)-X@coef))
coefb=np.linalg.lstsq(X,b,rcond=None)[0]
print("OLS A bias onto output weights",coefb, "resid", np.std(b-X@coefb))
print("Mean A and b by fc2 argmax (weight only)")
for j in range(12):
    idx=np.argmax(B,axis=0)==j
    print(j,idx.sum(), np.mean(A[idx]),np.mean(b[idx]), np.mean(B[:,idx]))
print("Singular values A",np.linalg.svd(A,compute_uv=False)[:25])
print("Singular values centered A",np.linalg.svd(A-A.mean(1,keepdims=True),compute_uv=False)[:25])
print("Top projection of A to constant column direction")
uu,ss,vv=np.linalg.svd(A,full_matrices=False)
print("sqrt(N)*means of right singular vectors",vv[:20].sum(1)/np.sqrt(128))
print("B quantiles")
print(np.percentile(B,[0,10,25,50,75,90,100],axis=1).T)
print("A row table [id, Amean,Astd,Abias,Bmean,Bstd,Bmax, maxBbreed]")
for i in range(128):
    print(i,np.round(stats[i],4), np.argmax(B[:,i]))

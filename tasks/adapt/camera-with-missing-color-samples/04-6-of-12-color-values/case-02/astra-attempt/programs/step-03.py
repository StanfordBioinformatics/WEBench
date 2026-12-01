# WHY: Derive and fold a covariance-based linear demosaicer into conv1.
# All diagnostics below are matrix/covariance calculations, not network runs.
import numpy as np
S=np.load("/work/source_arrays.npz")
P=np.load("/work/patch_statistics.npz")
K=S["conv1_w"].reshape(96,12)
mu=P["mu"]; Sigma=P["cov_full"]
C=S["cam_resp"]
A=np.zeros((12,12))
for a in range(2):
    for b in range(2):
        j=2*a+b
        for k in range(3):
            for c in range(3):
                A[4*k+j,4*c+j]=C[a,b,k,c]
active=np.flatnonzero(np.linalg.norm(A,axis=1)>0)
B=A[active]
Y=B@Sigma@B.T
T=np.zeros((12,12))
T[:,active]=np.linalg.solve(Y,B@Sigma).T
d=2*(A@np.ones(12)-np.ones(12))
offset=mu-T@(A@mu+d)
Knew=K@T
new={k:S[k].copy() for k in S.files if k!="cam_resp"}
new["conv1_w"]=Knew.reshape(96,3,2,2)
new["bn1_mean"]=S["bn1_mean"]-K@offset
np.savez("/work/answer.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in new.items()})
np.savez("/work/demosaic_algebra.npz",A=A,T=T,d=d,offset=offset,active=active)
post=Sigma-T@A@Sigma
post=(post+post.T)/2
vv=np.einsum("ni,ij,nj->n",K,Sigma,K)
lost=np.einsum("ni,ij,nj->n",K,post,K)
rel=lost/vv
print("Active measurements:",active)
print("Camera measurement covariance eigenvalues:",np.linalg.eigvalsh(Y))
print("Posterior covariance eigenvalues:",np.linalg.eigvalsh(post))
print("Unrecoverable patch variance fraction:",np.trace(post)/np.trace(Sigma))
print("Expected reconstruction RMS in RGB [0,1] units:",np.sqrt(np.trace(post)/12)/4)
print("Conv1 lost-variance fraction percentiles [0,25,50,75,90,100]:",np.percentile(rel,[0,25,50,75,90,100]))
print("Conv1 weighted aggregate lost variance:",lost.sum()/vv.sum())
print("Highest-loss conv1 channels:",sorted(enumerate(rel),key=lambda kv:-kv[1])[:12])
print("Measurement consistency max error:",np.max(abs(A@T@A-A)))
print("Mean-folding identity max error:",np.max(abs(Knew@(A@mu+d)-new["bn1_mean"]-(K@mu-S["bn1_mean"]))))
print("Transform entry range:",T.min(),T.max())
print("New conv1 entry range:",Knew.min(),Knew.max())
print("Saved",len(new),"arrays to /work/answer.npz")

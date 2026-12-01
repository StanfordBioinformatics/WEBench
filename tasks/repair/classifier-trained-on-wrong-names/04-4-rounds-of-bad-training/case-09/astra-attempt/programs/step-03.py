# WHY: Analyze class contrasts and adjacent-layer singular directions to distinguish harmless common weights from relabelling-related structure.
import numpy as np
z=np.load("/work/heads.npz"); A,a,B,b=[z[k] for k in ("A","a","B","b")]
S=np.array([0,1,2,3,5,6,7,8,10]); T=np.array([4,9,11])
G=[[0,1,3,11],[2,8,10,4],[5,6,7,9]]
d=B[T].mean(0)-B[S].mean(0)
Ac=np.c_[A,a]; Bc=np.c_[B,b]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("contrast d quantiles",np.quantile(d,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("d bias",b[T].mean()-b[S].mean(),"d norm",np.linalg.norm(d))
print("row bias",b)
print("d/constant cosine",d.sum()/np.linalg.norm(d)/np.sqrt(128))
U,s,Vt=np.linalg.svd(Ac,full_matrices=False)
print("fc1 top singular direction cosines with hidden contrasts")
directions=np.stack([np.ones(128),d,B[T].mean(0),B[S].mean(0),A.mean(1),a])
directions/=np.linalg.norm(directions,axis=1)[:,None]
print(np.c_[s[:16],U[:,:16].T@directions.T])
print("fc1 right sv cosine with constant input", Vt[:16,:128].sum(1)/np.sqrt(128))
print("within missing group contrasts: mean norm residual to group mean")
for g in G:
    C=B[g[:3]]-B[g[:3]].mean(0)
    print(g,"residual norms",np.linalg.norm(C,axis=1),"target minus missing norm",np.linalg.norm(B[g[3]]-B[g[:3]].mean(0)))
print("per group target-minus-missing d matrix")
D=np.stack([B[g[3]]-B[g[:3]].mean(0) for g in G])
print("cosines",D@D.T/np.linalg.norm(D,axis=1)[:,None]/np.linalg.norm(D,axis=1)[None,:])
print("D mean/std",np.c_[D.mean(1),D.std(1)])
print("C=A^T*d,norm,mean",np.linalg.norm(A.T@d),np.mean(A.T@d))
print("A*d cross row source target (B@A@constant)", B@A.mean(1))
# Gram spectra after common output centering and after contrasting away target status.
Q=np.eye(12)-np.ones((12,12))/12
status=np.zeros(12);status[T]=1/3;status[S]=-1/9
P=Q-np.outer(status,status)/(status@status)
print("centered B spectrum",np.linalg.svd(Q@B,compute_uv=False))
print("status-removed B spectrum",np.linalg.svd(P@B,compute_uv=False))
print("A colmean correlation with last conv bias",np.corrcoef(A.mean(0), W["conv6_b"])[0,1])
print("conv6 bias quantile",np.quantile(W["conv6_b"],[0,.1,.25,.5,.75,.9,1]))

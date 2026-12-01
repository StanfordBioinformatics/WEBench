# WHY: Construct a weight-moment-based inverse of the broad two-layer amplification, then inspect only the resulting weights.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=190)
z=np.load("/work/head.npz"); A=z["A"]; B=z["B"]
p=np.load("/work/coupled_moments.npz")
d=p["d"]; m=p["m"]; c=float(p["cosh"]); a=float(p["acoef"]); b=float(p["bcoef"])
T=np.load("/work/decomp.npz")["T"]; Q=np.load("/work/decomp.npz")["Q"]
t=np.full(12,-.25); t[[0,1,10]]=.75
m0=c*(m-a*d)
d0=c*((d-d.mean())-b*(m-m.mean()))
u=m0-m
bias_ratio=np.cov(A[:,-1],d,bias=True)[0,1]/np.cov(m,d,bias=True)[0,1]
v=np.r_[np.ones(128),bias_ratio]
A0=A+np.outer(u,v)
B0=B+np.outer(t,np.r_[d0-d,-(B[[0,1,10],-1].mean()-B[[2,3,4,5,6,7,8,9,11],-1].mean())])
U1=np.zeros((128,12));V1=np.zeros((129,12));U2=np.eye(12);V2=(B0-B).T.copy()
U1[:,0]=u;V1[:,0]=v
np.savez("/work/coupled.npz",U1=U1,V1=V1,U2=U2,V2=V2)
np.savez("/work/coupled_head.npz",A=A0,B=B0)
print("delta norms",np.linalg.norm(A0-A),np.linalg.norm(B0-B))
print("A0 rowmean mean/std",A0[:,:128].mean(1).mean(),A0[:,:128].mean(1).std())
print("A0 bias mean/std",A0[:,-1].mean(),A0[:,-1].std())
print("B0 row means",B0[:,:128].mean(1),"bias",B0[:,-1])
print("B0 centered row norms",np.linalg.norm(B0[:,:128]-B0[:,:128].mean(0),axis=1))
print("A0 spectrum",np.linalg.svd(A0,compute_uv=False)[:15])
print("B0 spectrum",np.linalg.svd(B0-B0.mean(0),compute_uv=False))
J=np.eye(12)-np.ones((12,12))/12
C=(J@B0[:,:128])@A0[:,:128]
Cc=C-C.mean(1,keepdims=True)
print("effective C0 rowmeans",C.mean(1))
print("T C0 means", (T@C).mean(1))
print("C0 group contrast / groupmean products")
print(T@Cc@Cc.T@Q.T)
print("C0 groupmean norms",np.linalg.norm(Q@Cc,axis=1))
print("C0 winner contrast norms",np.linalg.norm(T@Cc,axis=1))
print("C0 within-group cosine")
for g in [[0,3,6,7],[1,2,5,11],[10,4,8,9]]:
    print(g,np.corrcoef(C[g]))
K=np.load("/work/gram.npz")["K"]
off=np.triu_indices(128,1)
print("A0 Gram corr trunk",np.corrcoef((A0[:,:128].T@A0[:,:128])[off],K[off])[0,1])
print("outgoing contrast correction range",np.min(d-d0),np.max(d-d0))

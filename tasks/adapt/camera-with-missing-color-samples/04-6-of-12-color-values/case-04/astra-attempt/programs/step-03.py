# WHY: Construct the camera-conditioned linear estimator from weight-derived moments,
# fold it into conv1/BN1, and quantify unrecoverable variance using weights only.
import numpy as np
S=np.load("/work/source_weights.npz")
D=np.load("/work/moment_diagnostics.npz")
A=S["conv1_w"].reshape(96,12)
C=D["covariance_full"]
m=D["mean_full"]
R=S["cam_resp"]
M=np.zeros((12,12))
for a in range(2):
    for b in range(2):
        s=2*a+b
        for k in range(3):
            for c in range(3):
                M[k*4+s,c*4+s]=R[a,b,k,c]
active=np.flatnonzero(np.any(M!=0,axis=1))
H=M[active]
K=C@H.T@np.linalg.inv(H@C@H.T)
T=np.zeros((12,12))
T[:,active]=K
offset=2*(M@np.ones(12)-np.ones(12))
b=m-T@(M@m+offset)
B=A@T
bias=A@b
net={k:np.array(S[k],dtype=np.float64) for k in S.files if k!="cam_resp"}
net["conv1_w"]=B.reshape(96,3,2,2)
net["bn1_mean"]=S["bn1_mean"]-bias
np.savez("/work/answer.npz",**net)
np.savez("/work/reconstruction.npz",M=M,T=T,b=b,mean=m,covariance=C,offset=offset)
E=C-C@H.T@np.linalg.solve(H@C@H.T,H@C)
loss=np.einsum("oi,ij,oj->o",A,E,A)
fraction=loss/S["bn1_var"]
print("active measurement rows",active)
print("measurement covariance condition",np.linalg.cond(H@C@H.T))
print("max camera consistency error",np.max(abs(M@T@M-M)))
print("max coefficient",np.max(abs(B)))
print("unrecoverable input variance fraction",np.trace(E)/np.trace(C))
print("conv1 unrecoverable variance fractions, quantiles",
      np.quantile(fraction,[0,.25,.5,.75,.9,.95,1]))
print("average per-feature lost variance fraction",fraction.mean())
worst=np.argsort(fraction)[-12:]
print("worst feature indices",worst)
print("worst fractions",fraction[worst])
DC=np.repeat(np.eye(3),4,axis=0).reshape(3,4,3).reshape(12,3)
print("constant-RGB reconstruction operator error\n",(T@M@DC-DC).reshape(3,4,3))
print("source mean reconstruction max error",np.max(abs(T@(M@m+offset)+b-m)))
print("all candidate arrays valid bounds",
      all(np.isfinite(x).all() and np.max(abs(x))<=1e6 for x in net.values()))

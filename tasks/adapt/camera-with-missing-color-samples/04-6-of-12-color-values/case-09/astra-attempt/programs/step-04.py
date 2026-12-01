# WHY: Derive the affine camera inverse and quantify uncertainty using weight-derived moments only.
import numpy as np
S=np.load("/work/source_arrays.npz")
P=np.load("/work/patch_moments.npz")
F=S["conv1_w"].reshape(96,12)
C=P["C_full"]
mu=P["mu"]
R=S["cam_resp"]
A=np.zeros((12,12))
for a in range(2):
    for b in range(2):
        q=2*a+b
        for k in range(3):
            for c in range(3):
                A[k*4+q,c*4+q]=R[a,b,k,c]
active=np.flatnonzero(np.any(A!=0,axis=1))
B=A[active]
K=np.zeros((12,12))
K[:,active]=np.linalg.solve(B@C@B.T,B@C).T
d=2*(A@np.ones(12)-1)
offset=mu-K@(A@mu+d)
Cr=C-K@A@C
Cr=(Cr+Cr.T)/2
var=np.einsum("oi,ij,oj->o",F,C,F)
err=np.einsum("oi,ij,oj->o",F,Cr,F)
ratio=1-err/var
print("active camera coordinates",active)
print("measurement covariance eigenvalues",np.linalg.eigvalsh(B@C@B.T))
print("measurement consistency error",np.max(np.abs(B@K[:,active]-np.eye(6))))
print("mean consistency error",np.max(np.abs(K@(A@mu+d)+offset-mu)))
print("unrecoverable patch variance fraction",np.trace(Cr)/np.trace(C))
print("conv1 explained-variance fraction quantiles",np.quantile(ratio,[0,.1,.25,.5,.75,.9,1]))
print("BN-scaled RMS uncertainty",np.sqrt(np.mean(err*S["bn1_g"]**2/(S["bn1_var"]+1e-5))))
ix=np.argsort(ratio)[:20]
print("least explained filters: index, explained fraction, BN gamma, BN beta, source variance")
for i in ix:
    print(i,ratio[i],S["bn1_g"][i],S["bn1_b"][i],var[i])
flat=np.kron(np.eye(3),np.ones((4,1)))
print("constant-color reconstruction error operator:\n",(K@A-np.eye(12))@flat)
np.savez("/work/camera_inverse.npz",A=A,K=K,offset=offset,C_res=Cr,ratio=ratio)

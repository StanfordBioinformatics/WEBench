# WHY: Derive a covariance-weighted camera inverse and quantify information loss using weights and recovered moments only.
import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=160)
S=np.load("/work/moment_analysis.npz")
C=S["Cfull"]; mu=S["mu12"]
A=np.asarray(W["conv1_w"]).reshape(96,12)
R=np.asarray(W["cam_resp"])
Mfull=np.zeros((12,12))
for a in range(2):
    for b in range(2):
        s=2*a+b
        for k in range(3):
            for c in range(3):
                Mfull[k*4+s,c*4+s]=R[a,b,k,c]
active=np.flatnonzero(np.linalg.norm(Mfull,axis=1)>0)
M=Mfull[active]
d=2*(M.sum(axis=1)-1)
V=M@C@M.T
L=np.linalg.solve(V,M@C).T
P=L@M
E=(np.eye(12)-P)@C@(np.eye(12)-P).T
loss=np.einsum("oi,ij,oj->o",A,E,A)
ratio=1-loss/np.asarray(W["bn1_var"])
print("active camera coordinates",active)
print("camera observation covariance eigenvalues",np.linalg.eigvalsh(V))
print("reconstruction coefficients",L)
print("reconstruction DC colour transform",P@np.kron(np.eye(3),np.ones((4,1))))
print("RGB standardized residual rms",np.sqrt(np.diag(E)).reshape(3,4))
print("fraction of total pixel variance retained",1-np.trace(E)/np.trace(C))
print("conv1 explained variance quantiles",np.quantile(ratio,[0,.05,.1,.25,.5,.75,.9,1]))
print("conv1 explained variance by channel",ratio)
print("camera identity residual",np.linalg.norm(M@L-np.eye(5)))
H=S["H"]
print("posterior spatial mode variance",np.einsum("csdt,ms,mt->mc",E.reshape(3,4,3,4),H,H))
np.savez("/work/camera_inverse.npz",C=C,mu=mu,Mfull=Mfull,M=M,active=active,d=d,L=L,E=E,ratio=ratio)

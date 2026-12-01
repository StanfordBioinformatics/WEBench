# WHY: Analyze camera ambiguity and compare two analytic inverse mechanisms using weights and covariance only.
import numpy as np
S=dict(np.load("/work/source_arrays.npz"))
E=dict(np.load("/work/camera_inverse.npz"))
Sigma,M,R,H=(E[k] for k in ("Sigma","M","R","H"))
active=np.flatnonzero(np.linalg.norm(M,axis=1))
Ma=M[active]
D=np.kron(np.eye(3),np.ones((4,1)))
P=R@M
ev,U=np.linalg.eigh(E["post"])
np.set_printoptions(precision=5,suppress=True)
print("largest missing direction in RGB/site coordinates\n",U[:,-1].reshape(3,2,2))
print("same direction in color/spatial-mode coordinates\n",U[:,-1].reshape(3,4)@H.T)
print("DC reconstruction, output color/spatial-mode by input color:\n",
      np.einsum("csi,ms->cmi",(P@D).reshape(3,4,3),H))
# Minimum-variance correction subject to exact recovery of all constant RGB cells.
K=Ma@D
Q=Ma@Sigma@Ma.T
Ki=np.linalg.solve(Q,K)
Rdc_a=R[:,active]+(D-R[:,active]@K)@np.linalg.solve(K.T@Ki,Ki.T)
Rdc=np.zeros((12,12)); Rdc[:,active]=Rdc_a
print("DC-exact residual",np.max(np.abs(Rdc@M@D-D)))
V=S["conv1_w"].reshape(96,12)
bnscale=S["bn1_g"]/np.sqrt(S["bn1_var"]+1e-5)
for name,R0 in [("Wiener",R),("DC-exact",Rdc)]:
    E0=np.eye(12)-R0@M
    cov=E0@Sigma@E0.T
    lost=np.einsum("oi,ij,oj->o",V,cov,V)
    print(name,"max inverse coefficient",np.max(abs(R0)),
          "input error trace",np.trace(cov),
          "normalized feature MSE",np.mean(lost*bnscale**2))
# Six-dimensional model: constant chroma plus independent achromatic site variations.
L=np.zeros((12,6)); L[:,:3]=D
for m in range(1,4):
    L[:,m+2]=np.tile(H[m],3)
print("achromatic-model singular values",np.linalg.svd(Ma@L,compute_uv=False))
np.savez("/work/inverse_comparison.npz",Rdc=Rdc)

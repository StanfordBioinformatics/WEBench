# WHY: Assemble the chosen analytic design, preserve every colour DC sum,
# restore interior spectral energy, and write the required float64 tensors.
# Only weight-space diagnostics are computed.
import numpy as np
z=np.load("/work/source_weights.npz")
pr=np.load("/work/refined_prior.npz")
ans=np.load("/work/spectral_envelope_design.npy").astype(np.float64)
src=z["conv1_w"].astype(np.float64)
coords=pr["coords"]; I=np.flatnonzero(abs(coords[:,1])<=1)
R=pr["R"]; Rt=R[np.ix_(I,I)]
ce,cv=np.linalg.eigh(pr["Cc"])
T=np.diag(np.sqrt(ce))@cv.T@pr["Q"]
V=np.einsum("ac,ocij->oaij",T,src).reshape(32,3,15)
U=np.einsum("ac,ocij->oaij",T,ans).reshape(32,3,9)
L=np.linalg.cholesky(Rt)
d=np.linalg.solve(L,np.ones(9))
D=V.sum(2)[:,:,None]*d[None,None,:]/(d@d)
Y=U@L
free=Y-D
source_energy=np.einsum("oci,ij,ocj->o",V,R,V)
fixed_energy=np.sum(D*D,axis=(1,2))
free_energy=np.sum(free*free,axis=(1,2))
gain=np.sqrt(np.maximum(source_energy-fixed_energy,0)/free_energy)
Yfinal=D+gain[:,None,None]*free
Uf=np.linalg.solve(L.T,Yfinal.reshape(-1,9).T).T.reshape(32,3,3,3)
final=np.einsum("ca,oaij->ocij",np.linalg.inv(T),Uf).astype(np.float64)
bias=z["conv1_b"].astype(np.float64).copy()
np.savez("/work/answer.npz",conv1_w=final,conv1_b=bias)
np.set_printoptions(precision=5,suppress=True)
print("Final interior energy-restoration gains:",gain)
print("Largest DC-sum discrepancy:",
      np.max(abs(final.sum((2,3))-src.sum((2,3)))))
print("Bias identical to source:",np.array_equal(bias,z["conv1_b"]))
print("Maximum absolute weight:",np.max(abs(final)))
print("Finite:",np.isfinite(final).all() and np.isfinite(bias).all())
print("Shapes/dtypes:",final.shape,final.dtype,bias.shape,bias.dtype)
F=V.reshape(32,45)
for name,mask in [("interior",np.ones_like(R)),("path-weighted",pr["pathpad"])]:
    Rs=R*mask
    A=np.einsum("oci,ij,pcj->op",V,Rs,V)
    Ut=np.einsum("ac,ocij->oaij",T,final).reshape(32,3,9)
    At=np.einsum("oci,ij,pcj->op",Ut,Rs[np.ix_(I,I)],Ut)
    cross=np.einsum("oci,ij,ocj->o",V,Rs[:,I],Ut)
    corr=cross/np.sqrt(np.diag(A)*np.diag(At))
    print(name,"relative kernel-Gram discrepancy:",np.linalg.norm(At-A)/np.linalg.norm(A))
    print(name,"spectral norm ratios:",np.sqrt(np.diag(At)/np.diag(A)))
    print(name,"aligned kernel correlations:",corr)
print("Wrote /work/answer.npz")

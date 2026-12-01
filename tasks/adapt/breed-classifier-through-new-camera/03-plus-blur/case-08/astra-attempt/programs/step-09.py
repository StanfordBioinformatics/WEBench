# WHY: Solve a single coefficient-space projection for the linear and curvature
# camera terms, then preserve each source kernel's metric norm. This is tensor
# algebra only: no inputs, network outputs, or activations are evaluated.
import numpy as np
d=np.load("/work/stationary_operator.npz")
p=np.load("/work/photometric_design.npz")
diag=np.load("/work/final_design_diagnostics.npz")
A=float(W["cam_gain"][0])*np.asarray(W["cam_mix"])
L=np.diag(p["slope"])@A
Ccol=d["Ccol"]
# Gram and cross-Gram matrices of the camera/source coefficient operators.
Qtotal=np.kron(L@Ccol@L.T,d["Q"])+np.kron(p["Ny"],diag["Qcurv"])
P=np.kron(L@Ccol,d["R"])
Qtotal=(Qtotal+Qtotal.T)/2
source=np.asarray(W["conv1_w"],dtype=np.float64).reshape(32,45)
projected=np.linalg.solve(Qtotal,P@source.T).T
target=diag["target_norm2"]
projected_norm=np.einsum("oi,ij,oj->o",projected,Qtotal,projected)
scale=np.sqrt(target/projected_norm)
new=projected*scale[:,None]
oldfile=np.load("/work/answer.npz")
old=oldfile["conv1_w"].reshape(32,45)
cross=source@P.T
old_cos=np.einsum("oi,oi->o",old,cross)/target
new_cos=np.einsum("oi,oi->o",new,cross)/target
assert np.all(new_cos >= old_cos-1e-9)
new=new.reshape(32,3,15)
valid=p["valid"].reshape(15)
source=source.reshape(32,3,15)
old_centre=np.einsum("ocp,p,c->o",source,valid,p["mu"])
new_centre=np.einsum("ocp,p,c->o",new,valid,p["my"])
answer={k:oldfile[k].astype(np.float64,copy=True) for k in oldfile.files}
answer["conv1_w"]=new.reshape(32,3,3,5)
answer["conv1_b"]=(np.asarray(W["conv1_b"])+old_centre-new_centre).astype(np.float64)
for k,a in answer.items():
    assert a.shape==np.asarray(W[k]).shape
    assert a.dtype==np.float64 and np.all(np.isfinite(a))
    assert np.max(np.abs(a))<=1e6
np.savez("/work/answer.npz",**answer)
print("Coefficient-space cosine, old/new median:",
      float(np.median(old_cos)),float(np.median(new_cos)))
print("Coefficient-space cosine, new range:",
      float(new_cos.min()),float(new_cos.max()))
print("Norm-preserving projection scales",np.round(scale,4))
print("Largest submitted magnitude",max(float(np.max(np.abs(a))) for a in answer.values()))
print("Final archive contains",len(answer),"arrays")

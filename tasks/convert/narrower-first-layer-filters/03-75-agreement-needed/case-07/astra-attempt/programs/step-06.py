# WHY: Finalize a conservative, entirely weight-derived conversion and verify its invariants.
import numpy as np
from scipy.optimize import minimize

G=np.load("/work/projection_geometry.npz")
O=np.load("/work/composite_objective.npz")
F=np.asarray(W["conv1_w"],dtype=np.float64).reshape(32,45)
Ct,Cts=G["Ct"],G["Cts"]
base=G["base"]
R,radii=O["R"],O["radii"]
initial=np.load("/work/norm_restored.npz")["conv1_w"].reshape(32,27)
strength=.5
H=O["Hdiag"]+strength*O["Hcomp"]
rhs=O["rhsdiag"]+strength*O["rhscomp"]
constant=float(O["diagconstant"]+strength*O["constant"])

def unpack(u):
    raw=u.reshape(32,24)
    lengths=np.linalg.norm(raw,axis=1)
    z=raw*(radii/lengths)[:,None]
    return base+z@R.T,z,lengths

def objective(u):
    X,z,lengths=unpack(u)
    x=X.ravel()
    hx=H@x
    grad=(2*(hx-rhs).reshape(32,27))@R
    unit=z/radii[:,None]
    grad=(grad-unit*np.sum(grad*unit,axis=1,keepdims=True))*(radii/lengths)[:,None]
    return float(x@hx-2*rhs@x+constant),grad.ravel()

u0=((initial-base)@Ct@R).ravel()
result=minimize(objective,u0,jac=True,method="L-BFGS-B",
                options={"maxiter":250,"ftol":1e-12,"gtol":1e-8,"maxls":30})
X,_,_=unpack(result.x)
answer_w=np.ascontiguousarray(X.reshape(32,3,3,3),dtype=np.float64)
answer_b=np.asarray(W["conv1_b"],dtype=np.float64).copy()
np.savez("/work/answer.npz",conv1_w=answer_w,conv1_b=answer_b)

power=G["source_power"]
newpower=np.einsum("oi,ij,oj->o",X,Ct,X)
dc_error=np.max(np.abs(answer_w.sum(axis=(2,3))-np.asarray(W["conv1_w"]).sum(axis=(2,3))))
cross=np.einsum("oi,ij,oj->o",X,Cts,F)
x=X.ravel()
print("Converged:",result.success,"iterations:",result.nit)
print("First-kernel metric error:",
      float(x@(O["Hdiag"]@x)-2*O["rhsdiag"]@x+O["diagconstant"]))
print("Composite-kernel metric error:",
      float(x@(O["Hcomp"]@x)-2*O["rhscomp"]@x+O["constant"]))
print("Maximum channel-sum error:",dc_error)
print("Maximum relative spectral-norm-squared error:",np.max(np.abs(newpower/power-1)))
print("Bias unchanged:",np.array_equal(answer_b,np.asarray(W["conv1_b"])))
print("Metric cosines:",cross/np.sqrt(power*newpower))
print("Max absolute submitted entry:",max(np.max(np.abs(answer_w)),np.max(np.abs(answer_b))))
with np.load("/work/answer.npz") as a:
    print("Submission:",[(k,a[k].shape,str(a[k].dtype)) for k in a.files])
    assert set(a.files)=={"conv1_w","conv1_b"}
    assert all(np.isfinite(a[k]).all() and np.max(np.abs(a[k]))<=1e6 for k in a.files)
print("Network executions used: 0. Photograph agreement has not been measured.")

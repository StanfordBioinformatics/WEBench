# WHY: FINAL_WEIGHT_PROJECTION -- optimize a weight-only kernel objective under
# exact DC and quadratic-norm constraints, then write the required submission.
import numpy as np
from scipy.linalg import null_space, eigh
from scipy.optimize import minimize
d=np.load("/work/design_metric.npz")
c=np.load("/work/composition_metric.npz")
w=np.asarray(W["conv1_w"],float).reshape(32,45)
b=np.asarray(W["conv1_b"],float)
Q=d["Q"];Qt=d["Qt"];B=d["B"];inner=d["inner"]
Ht=c["Ht"];rhs=c["rhs"]
dc=d["dc"]
es=d["source_energy"]
edc=np.einsum("oi,ij,oj->o",dc,Qt,dc)
radius=np.sqrt(es-edc)
Dsingle=np.kron(np.eye(3),np.ones((9,1)))
Z=null_space(Dsingle.T)
eig,U=eigh(Z.T@Qt@Z)
R=Z@((U/np.sqrt(eig))@U.T)
initial=np.load("/work/downstream_aware.npz")["conv1_w"].reshape(32,27)
z0=((initial-dc)@Qt@R)/radius[:,None]
z0/=np.linalg.norm(z0,axis=1,keepdims=True)
p0=initial.ravel()
offset=Ht@p0-rhs
def weights_from_z(zflat):
    z=zflat.reshape(32,24)
    lengths=np.linalg.norm(z,axis=1,keepdims=True)
    u=z/lengths
    p=dc+(radius[:,None]*u)@R.T
    return p,u,lengths
def objective(zflat):
    p,u,lengths=weights_from_z(zflat)
    delta=p.ravel()-p0
    value=delta@Ht@delta+2*offset@delta
    gp=(2*(Ht@delta+offset)).reshape(32,27)
    gu=(gp@R)*radius[:,None]
    gz=(gu-u*np.sum(gu*u,axis=1,keepdims=True))/lengths
    return value,gz.ravel()
fit=minimize(objective,z0.ravel(),jac=True,method="L-BFGS-B",
             options={"maxiter":500,"ftol":1e-13,"gtol":1e-9,"maxls":40})
p,_,_=weights_from_z(fit.x)
bp=b+w@d["meanfull"]-p@d["meantarget"]
answer_w=np.ascontiguousarray(p.reshape(32,3,3,3),dtype=np.float64)
answer_b=np.ascontiguousarray(bp,dtype=np.float64)
assert np.isfinite(answer_w).all() and np.isfinite(answer_b).all()
assert max(np.abs(answer_w).max(),np.abs(answer_b).max())<=1e6
np.savez("/work/answer.npz",conv1_w=answer_w,conv1_b=answer_b)

embed=np.zeros_like(w);embed[:,inner]=p
error=(w-embed).ravel()
per_error=np.einsum("oi,ij,oj->o",w-embed,Q,w-embed)/es
energies=np.einsum("oi,ij,oj->o",p,Qt,p)
dc_error=np.max(np.abs(p.reshape(32,3,9).sum(2)-w.reshape(32,3,15).sum(2)))
baseline=np.load("/work/dc_and_norm.npz")["conv1_w"].reshape(32,27)
change=p-baseline
print("Optimizer:",fit.success,fit.message,"iterations",fit.nit)
print("Combined weight objective:",error@c["H"]@error)
print("First-layer and composed contributions:",error@c["H1"]@error,error@c["H2"]@error)
print("Mean relative first-layer squared error:",per_error.mean())
print("Maximum DC error:",dc_error)
print("Maximum relative metric-norm error:",np.max(np.abs(energies/es-1)))
print("Mean/max relative squared change from DC/norm baseline:",
      np.mean(np.einsum("oi,ij,oj->o",change,Qt,change)/es),
      np.max(np.einsum("oi,ij,oj->o",change,Qt,change)/es))
print("Maximum absolute weight/bias:",np.abs(answer_w).max(),np.abs(answer_b).max())
print("Per-filter Euclidean weight norms:",np.linalg.norm(p,axis=1))
print("Saved /work/answer.npz; no network evaluations were performed.")

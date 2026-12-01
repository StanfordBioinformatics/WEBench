# WHY: Construct the final layer by constrained weight-space optimization.
# Targets are source kernel sums, quadratic kernel energies, and products of
# supplied conv1/conv2 weights. No images or network behavior are used.
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize
d=np.load("/work/source_weights.npz")
p=np.load("/work/product_projection.npz")
g=np.load("/work/geometry.npz")
w=d["conv1_w"].reshape(32,3,15)
b=d["conv1_b"].copy()
keep=g["keep"]; pair=g["pair"]; mm=g["meanmask"]
S=p["spatial"]*(.5+.5*pair)
C=p["colour"]
S3=S[np.ix_(keep,keep)]
M3=np.kron(C,S3)
M5=np.kron(C,S)
base=p["baseline"].reshape(32,27)
source=w.reshape(32,45)
dc=w.sum(2)

# Minimum-energy component with the required RGB sums.
ones=np.ones(9)
profile=np.linalg.solve(S3,ones)
profile/=profile.sum()
D=(dc[:,:,None]*profile).reshape(32,27)
# Orthonormal coordinates for all zero-sum RGB kernel perturbations.
Z=np.kron(np.eye(3),null_space(np.ones((1,9))))
L=np.linalg.cholesky(Z.T@M3@Z)
B=np.linalg.solve(L,Z.T)
assert np.max(np.abs(B@M3@B.T-np.eye(24)))<1e-8

def energy(v,M):
    return np.einsum("ai,ij,aj->a",v,M,v)
es=energy(source,M5)
eb=energy(base,M3)
ed=energy(D,M3)
goal=eb+.8*np.maximum(es-eb,0.)
radius=np.sqrt(np.maximum(goal-ed,1e-14))
t0=((base-D)@Z)@L
t0/=np.linalg.norm(t0,axis=1,keepdims=True)
initial=D+(radius[:,None]*t0)@B

# Product metric plus a 4x local-kernel penalty.
M=p["product_metric"]+4*p["local_metric"]
ki=np.concatenate([keep+15*a for a in range(32)])
ws=w.transpose(0,2,1).reshape(480,3)
def unpack(tflat):
    t=tflat.reshape(32,24)
    tn=np.linalg.norm(t,axis=1,keepdims=True)
    u=t/tn
    wn=D+(radius[:,None]*u)@B
    return wn,u,tn
def objective(tflat):
    wn,u,tn=unpack(tflat)
    vals=wn.reshape(32,3,9).transpose(0,2,1).reshape(288,3)
    err=ws.copy()
    err[ki]-=vals
    me=M@err@C
    value=np.sum(err*me)
    gradw=(-2*me[ki]).reshape(32,9,3).transpose(0,2,1).reshape(32,27)
    gradz=gradw@B.T
    gradt=(radius[:,None]/tn)*(gradz-u*np.sum(gradz*u,axis=1,keepdims=True))
    return value,gradt.ravel()
opt=minimize(objective,t0.ravel(),method="L-BFGS-B",jac=True,
             options={"maxiter":1000,"ftol":1e-13,"gtol":1e-8,"maxls":40})
wn,_,_=unpack(opt.x)
wn=wn.reshape(32,3,3,3)
# Correct the global affine mean associated with the exact padding masks.
mu=p["mu"]
old_mean_kernel=(w*mm).sum(2)
new_mean_kernel=(wn.reshape(32,3,9)*mm[keep]).sum(2)
bn=b+(old_mean_kernel-new_mean_kernel)@mu

wn=np.asarray(wn,dtype=np.float64)
bn=np.asarray(bn,dtype=np.float64)
assert wn.shape==(32,3,3,3) and bn.shape==(32,)
assert np.isfinite(wn).all() and np.isfinite(bn).all()
assert max(np.max(np.abs(wn)),np.max(np.abs(bn)))<=1e6
np.savez("/work/answer.npz",conv1_w=wn,conv1_b=bn)

ef=energy(wn.reshape(32,27),M3)
print("Optimizer:",opt.success,opt.message,"iterations:",opt.nit)
print("Initial / final weight objective:",objective(t0.ravel())[0],opt.fun)
print("Max RGB-sum error:",np.max(np.abs(wn.sum((2,3))-dc)))
print("Max prescribed-energy error:",np.max(np.abs(ef-goal)))
print("Baseline / final energy fraction by filter:")
print(np.round(np.column_stack([eb/es,ef/es]),4))
print("Initial energy-restoration gains:",
      np.round(radius/np.sqrt(np.maximum(eb-ed,1e-14)),4))
print("Bias corrections:",np.round(bn-b,6))
print("Largest absolute submitted entry:",max(np.max(np.abs(wn)),np.max(np.abs(bn))))
print("Final filter 28, summed RGB:\n",np.round(wn[28].sum(0),5))
np.savez("/work/final_weight_diagnostics.npz",source_energy=es,
         baseline_energy=eb,final_energy=ef,goal_energy=goal,
         bias_correction=bn-b,objective=np.array([objective(t0.ravel())[0],opt.fun]))

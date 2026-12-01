# WHY: Write the closed-form minimizer of a weight-only projection/energy objective and validate its arrays.
import numpy as np
z=np.load("/work/source_weights.npz")
a=np.load("/work/design_analysis.npz")
w=z["conv1_w"]
b=z["conv1_b"]
C=a["metric"]
Ct=a["target_metric"]
cross=a["cross_metric"]
wf=w.reshape(32,45)
p=np.linalg.solve(Ct,(wf@cross).T).T
source_norm=a["source_metric_norms"]
projected_norm=np.sqrt(np.einsum("oi,ij,oj->o",p,Ct,p))
w2=z["conv2_w"]
s=np.sum(w2*w2,axis=(0,2,3))
d=np.sum(w2.sum(axis=(2,3))**2,axis=0)
lam=d/s
# Minimize, independently for each filter:
# s_i * ||source_i - embedded(target_i)||_C^2
# + d_i * (||target_i||_Ct - ||source_i||_C)^2.
# Cauchy-Schwarz fixes the optimal direction to p_i; the optimal norm is below.
target_norm=(projected_norm+lam*source_norm)/(1+lam)
new_flat=p*(target_norm/projected_norm)[:,None]
new_w=new_flat.reshape(32,3,1,5)

coords=np.array([(y,x) for y in [-1,0,1] for x in [-2,-1,0,1,2]])
grid=np.array([(y,x) for y in range(0,64,2) for x in range(0,64,2)])
valid=np.all((grid[:,None,:]+coords[None,:,:]>=0)&(grid[:,None,:]+coords[None,:,:]<64),axis=2)
cover=valid.mean(axis=0)
source_dc=(w.reshape(32,3,15)*cover[None,None,:]).sum(axis=2)
target_dc=(new_w[:,:,0,:]*cover[None,None,5:10]).sum(axis=2)
new_b=b+(source_dc-target_dc)@a["mean_rgb"]
new_w=np.asarray(new_w,dtype=np.float64)
new_b=np.asarray(new_b,dtype=np.float64)
assert new_w.shape==(32,3,1,5) and new_b.shape==(32,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.abs(new_w).max(),np.abs(new_b).max())<=1e6
np.savez("/work/answer.npz",conv1_w=new_w,conv1_b=new_b)

def coefficient_objective(q):
    nq=np.sqrt(np.einsum("oi,ij,oj->o",q,Ct,q))
    dot=np.einsum("oi,ij,oj->o",wf,cross,q)
    e=source_norm**2+nq**2-2*dot
    return np.sum(s*e+d*(nq-source_norm)**2)/np.sum(s*source_norm**2)
for name in ["sum","calibrated","midpoint"]:
    q=np.load("/work/"+name+".npz")["conv1_w"].reshape(32,15)
    print(name,"coefficient objective:",coefficient_objective(q))
print("answer coefficient objective:",coefficient_objective(new_flat))
print("Answer/source metric-norm ratios:",np.round(target_norm/source_norm,4))
print("Max absolute weight:",np.abs(new_w).max())
print("Max bias change:",np.abs(new_b-b).max())
print("Saved /work/answer.npz:",new_w.shape,new_b.shape,new_w.dtype,new_b.dtype)

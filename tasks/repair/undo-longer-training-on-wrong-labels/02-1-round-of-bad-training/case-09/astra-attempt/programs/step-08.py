# WHY: Write the analytic weight-only repair in the required rank-12 factor schema.
import numpy as np
d=np.load("/work/head_original.npz")
A,b,B,c=[d[k] for k in ["A","b","B","c"]]
z=np.load("/work/drift_stats.npz")
energy,f,C=z["energy"],z["f"],z["C"]
scales=np.load("/work/quantile_scales.npz")
ds=float(scales["source_shift"])
dt=float(scales["target_shift"])
S=np.array([2,5,7,9,10,11])
T=np.array([4,8])
unaffected=np.array([0,1,3,6])

# Reverse the output-layer shifts inferred from weight quantiles.
row_shift=np.zeros(12,dtype=np.float64)
row_shift[S]=ds
row_shift[T]=-dt
delta_B=row_shift[:,None]*f[None,:]
B_repaired=B+delta_B

# Separate learned-coordinate energy from class-contrast drift in fc1 row means.
P=B_repaired-B_repaired.mean(axis=0,keepdims=True)
X=np.column_stack([np.ones(128),energy,P.T])
coef=np.linalg.lstsq(X,A.mean(axis=1),rcond=None)[0]
beta=coef[-12:]
lam=(C@beta)/np.sum(C*C,axis=1)
delta_a=-(lam@(C@B_repaired))

# Bias gradients lack the respective dropout mask; use its inverse-square-root factor.
bias_factor=1/np.sqrt(0.7)
delta_b=bias_factor*delta_a
delta_c=bias_factor*row_shift

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,0]=delta_a
V1[0,:128]=1.0
V1[0,128]=bias_factor
U2=np.eye(12,dtype=np.float64)
V2=np.column_stack([delta_B,delta_c]).astype(np.float64)

answer={"U1":U1,"V1":V1,"U2":U2,"V2":V2}
for name,x in answer.items():
    assert x.dtype==np.float64 and np.isfinite(x).all()
    assert np.abs(x).max()<=1e6
assert np.array_equal(V2[unaffected],np.zeros((4,129)))
assert np.allclose(U1@V1,np.column_stack([np.outer(delta_a,np.ones(128)),delta_b]),atol=1e-15)
np.savez("/work/answer.npz",**answer)

print("output shift scales:",ds,dt)
print("first-layer contrast coefficients:",lam)
print("first-layer row-mean correction: mean/std/min/max",
      delta_a.mean(),delta_a.std(),delta_a.min(),delta_a.max())
print("edit Frobenius norms:",np.linalg.norm(U1@V1),np.linalg.norm(U2@V2))
print("repaired fc1 row-mean mean/std:",
      (A.mean(1)+delta_a).mean(),(A.mean(1)+delta_a).std())
print("saved /work/answer.npz")

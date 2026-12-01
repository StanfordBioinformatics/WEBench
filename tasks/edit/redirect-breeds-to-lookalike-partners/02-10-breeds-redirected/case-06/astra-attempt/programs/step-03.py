# WHY: Construct a weight-only, preservation-weighted envelope merger and suppress redirected output indices.
import numpy as np

A=np.asarray(W["fc2_w"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)
R=np.asarray(W["redirect"],dtype=int)
sources=R[:,0]
targets=R[:,1]
assert len(np.unique(np.concatenate([sources,targets])))==20

new_w=np.zeros((20,128),dtype=np.float64)
new_b=np.zeros(20,dtype=np.float64)
lower_w=[]
upper_w=[]
lower_b=[]
upper_b=[]

for s,t in R:
    lo_w=0.6*A[t]+0.4*A[s]
    lo_b=0.6*b[t]+0.4*b[s]
    hi_w=np.maximum(A[t],A[s])
    hi_b=max(b[t],b[s])
    new_w[t]=0.5*(lo_w+hi_w)
    new_b[t]=0.5*(lo_b+hi_b)
    lower_w.append(lo_w)
    upper_w.append(hi_w)
    lower_b.append(lo_b)
    upper_b.append(hi_b)

# With h >= 0, each redirected row is strictly below every retained row.
dominated_w=np.min(new_w[targets],axis=0)
dominated_b=float(np.min(new_b[targets])-1.0)
new_w[sources]=dominated_w
new_b[sources]=dominated_b

assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert np.max(np.abs(new_w))<=1e6 and np.max(np.abs(new_b))<=1e6
assert np.all(new_w[targets]>=dominated_w)
assert np.all(new_b[targets]>=dominated_b+1.0-1e-14)

np.savez("/work/answer.npz",new_fc2_w=new_w,new_fc2_b=new_b)

lo_w=np.asarray(lower_w)
hi_w=np.asarray(upper_w)
lo_b=np.asarray(lower_b)
hi_b=np.asarray(upper_b)
print("Saved /work/answer.npz")
print("Shapes/dtypes:",new_w.shape,new_w.dtype,new_b.shape,new_b.dtype)
print("Maximum absolute entries:",np.abs(new_w).max(),np.abs(new_b).max())
print("Envelope coefficient ordering:",
      np.all(lo_w<=new_w[targets]+1e-14),
      np.all(new_w[targets]<=hi_w+1e-14),
      np.all(lo_b<=new_b[targets]+1e-14),
      np.all(new_b[targets]<=hi_b+1e-14))
print("Minimum bias domination margin:",np.min(new_b[targets]-dominated_b))
print("Retained row norms:",np.round(np.linalg.norm(new_w[targets],axis=1),4))
print("No network evaluations or behavioral fitting were performed.")

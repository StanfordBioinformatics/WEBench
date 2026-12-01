# WHY: Inspect supplied weights and compute valid first-layer interval bounds over the entire box.
import numpy as np, os
print("W type", type(W))
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,a.dtype,"range",a.min(),a.max(),"nonzero",np.count_nonzero(a))
np.savez('/work/source_weights.npz', **{k:np.asarray(W[k]) for k in W})
a=W['W1']; b=W['b1']; lo=W['lo']; hi=W['hi']
lb=np.maximum(a,0)@lo+np.minimum(a,0)@hi+b
ub=np.maximum(a,0)@hi+np.minimum(a,0)@lo+b
print("lo",lo,"hi",hi)
print("L1 always off",np.where(ub<=0)[0].tolist())
print("L1 always on",np.where(lb>=0)[0].tolist())
print("W3",W['W3'])
print("W2 row nnz",np.count_nonzero(W['W2'],axis=1))
print("W2 col nnz",np.count_nonzero(W['W2'],axis=0))
np.savez('/work/bounds_initial.npz',l1=lb,u1=ub)
print("work files",os.listdir('/work'))

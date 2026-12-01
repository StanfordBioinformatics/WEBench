# WHY: Compare weight-only signatures across the two head layers; no activations or outputs are computed.
import numpy as np
z=np.load("/work/weights.npz")
A=z["fc2_w"]; F=z["fc1_w"]; b=z["fc1_b"]
m=F.mean(1); v=F.std(1); out=A.mean(0)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
stats=np.column_stack([m,v,b,np.linalg.norm(A,axis=0),out])
print("fc2-row correlation with fc1 mean/std/bias, outgoing norm/mean")
print(np.corrcoef(np.column_stack([A.T,stats]).T)[:12,12:])
print("fc2 row means in fc1 mean quartiles")
bins=np.array_split(np.argsort(m),4)
print(np.column_stack([A[:,ix].mean(1) for ix in bins]))
print("fc2 row quantiles")
print(np.quantile(A,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print("fc1 biases vs means correlation",np.corrcoef(m,b)[0,1])
print("fc1 column means/std quantiles")
print(np.quantile(np.column_stack([F.mean(0),F.std(0)]),[0,.1,.25,.5,.75,.9,1],axis=0))
print("Output row product with fc1 row-mean (weight matrix product):", A@m)
print("Per-group mean and mean contrast")
for ix in [[0,1,3,6],[2,7,8,10],[4,5,9,11]]:
    print(ix, A[ix].mean(1), (A[ix]@m))

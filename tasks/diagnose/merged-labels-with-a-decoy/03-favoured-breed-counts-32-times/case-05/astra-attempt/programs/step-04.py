# WHY: Encode the relabelling inferred from the head-weight statistics and validate its structural constraints.
import numpy as np
labels=np.array([5,6,6,5,4,5,6,6,5,9,10,11])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
assert M.dtype==np.float64
assert np.all((M==0.0)|(M==1.0))
assert np.all(M.sum(axis=1)==1.0)
np.savez("/work/answer.npz",M=M)

D=np.load("/work/head.npz")
V=D["V"]
suppressed=[0,1,2,3,7,8]
retained=[4,5,6,9,10,11]
for name,stat in [
    ("row mean",V.mean(axis=1)),
    ("row maximum",V.max(axis=1)),
    ("top-eight mean",np.sort(V,axis=1)[:,-8:].mean(axis=1))
]:
    print(name, "suppressed range:",(stat[suppressed].min(),stat[suppressed].max()),
          "retained range:",(stat[retained].min(),stat[retained].max()))
print("Class-to-label mapping:",labels.tolist())
print(M)

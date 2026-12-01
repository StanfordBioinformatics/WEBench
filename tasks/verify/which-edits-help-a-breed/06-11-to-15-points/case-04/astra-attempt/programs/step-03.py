# WHY: Examine shared algebraic structure in the edits and their alignment with head parameters.
import numpy as np
np.set_printoptions(precision=7,suppress=True,linewidth=200)
A=W["fc1_w"]; b=W["fc1_b"]; F=W["fc2_w"]
cs=[1,12,19,16,3,6,7,14,5,13]
V=np.array([W[f"edit{j}_dw"][c] for j,c in enumerate(cs)])
small=np.where(np.sqrt(np.mean(V**2,axis=0))<0.003)[0]
print("small columns",small)
print(V[:,small])
print("fc1 row sums",A.sum(axis=1))
print("fc2 feature norms",np.linalg.norm(F,axis=0))
print("conv6 bias",W["conv6_b"])
print("conv6 filter norms",np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1))
for j,c in enumerate(cs):
    d=V[j]
    print("edit",j,"A product norm",np.linalg.norm(d@A),"A product sum",(d@A).sum(),
          "bias inner product",d@b,
          "fc2 positive dot",d@np.maximum(F[c],0),
          "centered fc2 dot",d@(F[c]-F.mean(axis=0)))
print("edit6 two rows:")
print(W["edit6_dw"][[7,10]])
print("edit7 two rows:")
print(W["edit7_dw"][[14,11]])

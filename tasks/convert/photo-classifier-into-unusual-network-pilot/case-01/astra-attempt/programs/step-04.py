# WHY: Measure first-layer weight redundancies and scale bounds without constructing network activations.
import numpy as np
S=np.load("/work/source_weights.npz")
P=np.load("/work/pool1_kernel.npy")
for name,F in [("raw",S["w1"].reshape(8,-1)),("pooled",P.reshape(8,-1)),("DC",S["w1"].sum((2,3)))]:
    n=np.linalg.norm(F,axis=1)
    print(name,"cosine\n",np.round(F@F.T/np.outer(n,n),2))
    print(name,"norms",np.round(n,3))
    print(name,"svals",np.round(np.linalg.svd(F,compute_uv=False),3))
print("pooled L1",np.sum(abs(P),(1,2,3)))
print("DC absolute row sums",abs(S["w1"].sum((2,3))).sum(1))

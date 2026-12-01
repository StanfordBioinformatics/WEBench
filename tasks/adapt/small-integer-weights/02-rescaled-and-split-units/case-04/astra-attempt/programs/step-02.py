# WHY: Recover primitive integer first-layer rays and merge scaled duplicates using ReLU's positive homogeneity.
import numpy as np
np.set_printoptions(precision=12, suppress=True, linewidth=200)
S=np.load("/work/source_weights.npz")
V=np.column_stack([S["W1"], S["b1"]])
primitives=[]; groups=[]; scales=[]
for i,v in enumerate(V):
    vmax=np.max(np.abs(v))
    for k in range(1,128):
        trial=v/vmax*k
        p=np.rint(trial).astype(int)
        if np.max(np.abs(trial-p)) < 1e-9:
            scale=np.dot(v,p)/np.dot(p,p)
            break
    else:
        raise ValueError("No small integer ray")
    match=next((j for j,q in enumerate(primitives) if np.array_equal(p,q)),None)
    if match is None:
        match=len(primitives)
        primitives.append(p)
    groups.append(match); scales.append(scale)
P=np.array(primitives)
T=np.zeros((9,len(P)))
T[np.arange(9),groups]=scales
B2=S["W2"]@T
V2=np.column_stack([B2,S["b2"]])
print("Primitive first-layer augmented rows:\n",P)
print("Source first-layer group assignments:",groups)
print("Source first-layer scales:",scales)
print("First-layer reconstruction error:",np.max(np.abs(V-T@P)))
print("Reduced augmented second-layer weights:\n",V2)
print("Second-layer rows normalized by max abs:\n",V2/np.max(np.abs(V2),axis=1,keepdims=True))
print("Second-layer rows divided by nonzero bias:\n",V2[np.abs(V2[:,-1])>1e-12]/V2[np.abs(V2[:,-1])>1e-12,-1,None])
print("Unscaled output bias:",S["b3"]/S["out_scale"])
np.savez("/work/reduced_first.npz",P=P,T=T,V2=V2,groups=groups,scales=scales)

# WHY: Examine joint weight structure and stored BN statistics; no inputs or activations are computed.
import numpy as np
Z=np.load("/work/folded.npz"); A=Z["A"]; b=Z["b"]; F=Z["F"]
V=np.load("/work/weights.npz")
norm=np.linalg.norm(A,axis=1)
U=A/norm[:,None]; C=U@U.T
np.fill_diagonal(C,-2)
print("nearest filter cosines percentiles",np.percentile(C.max(axis=1),[0,25,50,75,100]))
print("filter norms",np.percentile(norm,[0,25,50,75,100]))
print("fc1 column norms",np.percentile(np.linalg.norm(F,axis=0),[0,25,50,75,100]))
P=F@A
for name,X in [("fc1_conv6",P),("fc2_fc1_conv6",V["fc2_w"]@P),("fc1_conv6_spatialsum",F@A.reshape(128,128,7).sum(axis=2))]:
    s=np.linalg.svd(X,compute_uv=False)
    print(name,"sv",np.round(s[:35],3))
    print("energy",[(r,round(np.sum(s[:r]**2)/np.sum(s**2),5)) for r in [5,10,15,20,30] if r<=len(s)])
for l in [4,5,6]:
    for k in ["gamma","beta","mean","var"]:
        x=V[f"bn{l}_{k}"]
        print(f"bn{l}_{k}", np.round(np.percentile(x,[0,25,50,75,100]),4))
# The matrices below are products of weights, useful for comparing linear and even-order structure.
gram=U@U.T
for power in [1,2,3,4]:
    gram_p=gram**power
    ev=np.linalg.eigvalsh(F@gram_p@F.T)[::-1]
    print("tensor_order",power,"energy",ev.sum(),"top20fraction",ev[:20].sum()/ev.sum())
# Spatial variation of convolution kernels and interaction of the two trainable layers.
ac=A.reshape(128,128,7)
print("conv6 energy by vertical tap",np.sum(ac**2,axis=(0,1)))
print("fraction constant spatial component",np.sum(ac.sum(axis=2)**2)/7/np.sum(ac**2))
print("fc1 row sums",np.percentile(F.sum(axis=1),[0,25,50,75,100]))
np.savez("/work/structure.npz",U=U,norm=norm,P=P)

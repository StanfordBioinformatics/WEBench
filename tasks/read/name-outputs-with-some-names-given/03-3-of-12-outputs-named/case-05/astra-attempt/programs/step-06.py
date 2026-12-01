# WHY: Test robustness of weight-only descriptors under regularized inverse transport and channel normalization.
import numpy as np
W=dict(np.load("/work/weights_copy.npz"))
D=dict(np.load("/work/descriptors1.npz"))
np.set_printoptions(precision=3,suppress=True,linewidth=160)
F=W["fc2_w"]-W["fc2_w"].mean(0)
K1=D["K1"]
mats=[W["fc1_w"]]+[D[f"K{i}"] for i in [6,5,4,3,2]]
out={}
for lam in [0.01,0.05,0.2,1.0,10.0]:
    for contrast in [False,True]:
        A=F.copy()
        for M in mats:
            u,s,v=np.linalg.svd(M,full_matrices=False)
            T=(u*(s/(s*s+lam*s[0]**2)))@v
            A=A@T
            if contrast:
                A=A-A.mean(0)
                A=np.maximum(A,0)
            A=A/np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-12)
        A=A-A.mean(0)
        # Least-squares projection onto the DC color structure of conv1 weights.
        rgb=A@np.linalg.pinv(K1).T
        rgb=rgb/np.maximum(np.linalg.norm(rgb,axis=1,keepdims=True),1e-12)
        out[f"inverse_{lam}_{contrast}"]=A
        print("inverse",lam,"contrast",contrast,"brightness,warm,green")
        print(np.c_[rgb.sum(1)/np.sqrt(3),(rgb[:,0]-rgb[:,2])/np.sqrt(2),
                    (2*rgb[:,1]-rgb[:,0]-rgb[:,2])/np.sqrt(6)])
# Layer-specific weight spatial coherence.
print("Class weight association with spatial coherence, by layer")
A=F@W["fc1_w"]
for i in [6,5,4,3,2,1]:
    C=W[f"conv{i}_w"]
    dc=C.sum((2,3))
    total=(C*C).sum((1,2,3))
    spatial_dc=(dc*dc).sum(1)/(C.shape[2]*C.shape[3])
    coherence=spatial_dc/total
    bias=W[f"conv{i}_b"]
    feats=np.c_[coherence,np.sqrt(total),bias]
    feats=(feats-feats.mean(0))/feats.std(0)
    aa=A/np.linalg.norm(A,axis=1,keepdims=True)
    print(i,np.round(aa@feats/np.sqrt(len(coherence)),3))
    if i>1:A=A@D[f"K{i}"]
np.savez("/work/inverse_weight_descriptors.npz",**out)

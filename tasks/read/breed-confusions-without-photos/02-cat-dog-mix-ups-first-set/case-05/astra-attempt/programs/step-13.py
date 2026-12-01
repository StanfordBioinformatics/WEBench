# WHY: Inspect pseudoinverse-based dual frames of weight-only path products at different depths, with fixed spectral regularization.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
W=np.load("/work/source_weights.npz")
T=dict(np.load("/work/path_contractions.npz"))
K=W["conv1_w"];dc=K.sum((2,3));lum=K.sum(1)
desc=np.c_[dc[:,0]-dc[:,2],dc[:,1]-(dc[:,0]+dc[:,2])/2,dc.sum(1),
           np.linalg.norm((lum-lum.mean((1,2),keepdims=True)).reshape(32,-1),axis=1)]
D=T["T1"]
saved={}
for l in [6,5,4,3,2,1]:
    X=T[f"T{l}"];G=X@X.T
    v,U=np.linalg.eigh(G)
    print("layer",l,"singular values",np.sqrt(np.maximum(v,0))[::-1])
    for r in [0,.001,.01]:
        inv=np.zeros_like(v);good=v>v.max()*1e-10
        inv[good]=1/(v[good]+r*v.max())
        p=(U*inv)@U.T@D
        p/=np.linalg.norm(p,axis=1,keepdims=True)
        saved[f"{l}_{r}"]=p
        print("ridge",r,"[warm green bright texture]\n",p@(desc/np.linalg.norm(desc,axis=0)))
np.savez("/work/depth_dual_frames.npz",**saved)

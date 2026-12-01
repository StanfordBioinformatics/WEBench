# WHY: Inspect spatial separability and channel structure directly in the convolution tensors.
import numpy as np
W=np.load("/work/source_weights.npz")
for i in [1,2,3,4,5,6]:
    K=W[f"conv{i}_w"]
    F=K.reshape(K.shape[0],K.shape[1],-1)
    A=F.reshape(-1,F.shape[-1])
    G=A.T@A
    sd=np.sqrt(np.diag(G))
    R=G/(sd[:,None]*sd[None,:])
    s=np.linalg.svd(A,compute_uv=False)
    ev=np.cumsum(s*s)/sum(s*s)
    print("conv",i,"spatial rank fractions",np.round(ev[:min(7,len(ev))],3))
    if i>=5:
        print("spatial cosines",np.round(R,2))
        u,s,v=np.linalg.svd(A,full_matrices=False)
        q=v[0]*np.sign(v[0].sum())
        print("common spatial factor",np.round(q/q.sum(),3))
        energies=[]
        signs=[]
        for B in F:
            _,sv,vv=np.linalg.svd(B,full_matrices=False)
            energies.append(sv[0]**2/sum(sv**2))
            z=vv[0]*np.sign(vv[0].sum())
            signs.append(np.all(z>=0))
        print("per-output rank1 mean/min/max",np.round([np.mean(energies),min(energies),max(energies)],3),
              "nonnegative leading factors",sum(signs))

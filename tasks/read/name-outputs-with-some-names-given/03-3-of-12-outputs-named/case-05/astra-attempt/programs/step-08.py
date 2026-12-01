# WHY: Decompose head-weight directions in successive weight dictionaries using regularized NNLS.
# The targets are derived only from weights, not examples, logits, or measured activations.
import numpy as np
from scipy.optimize import nnls
W=dict(np.load("/work/weights_copy.npz"))
D=dict(np.load("/work/descriptors1.npz"))
Ftr=dict(np.load("/work/descriptors2.npz"))["features"]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=W["fc2_w"]-W["fc2_w"].mean(0)
mats=[W["fc1_w"]]+[D[f"K{i}"] for i in [6,5,4,3,2]]
out={}
for lam in [0.03,0.2,1.0]:
    for target in ['signed','positive']:
        A=F.copy()
        if target=='positive':A=np.maximum(A,0)
        for M in mats:
            reg=lam*np.linalg.svd(M,compute_uv=False)[0]**2
            R=np.r_[M,np.eye(M.shape[1])*np.sqrt(reg)]
            Z=[]
            for a in A:
                z,_=nnls(R,np.r_[a,np.zeros(M.shape[1])],maxiter=3000)
                Z.append(z)
            A=np.array(Z)
            A=A/np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-12)
        out[f"{lam}_{target}"]=A
        Ac=A-A.mean(0)
        Ac=Ac/np.maximum(np.linalg.norm(Ac,axis=1,keepdims=True),1e-12)
        print("NNLS",lam,target,"brightness,warm,green,highpass,grayenergy")
        print((Ac@Ftr/np.sqrt(32))[:,:5])
        print("Strongest relative filter coefficients")
        print(np.argsort(Ac,axis=1)[:,-4:][:,::-1])
np.savez("/work/nonnegative_weight_decompositions.npz",**out)

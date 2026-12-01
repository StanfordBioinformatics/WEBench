# WHY: Compute nonnegative least-squares factorizations between supplied/derived weight tensors, not against examples or network behavior.
import numpy as np
from scipy.optimize import nnls
from scipy.spatial.distance import cdist
D=np.load("/work/weights_copy.npz")
P=np.load("/work/paths.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=D["fc2_w"]-D["fc2_w"].mean(0)
A0=[D["fc1_w"]]+[P[f"K{l}"] for l in [6,5,4,3,2]]
results={}
for mode in ["raw","center"]:
    q=F.copy()
    for ix,a in enumerate(A0):
        a=a.copy()
        if ix==3: a+=np.eye(96)
        scale=np.linalg.norm(a)/np.sqrt(a.shape[0])
        a/=scale
        reg=0.2
        mat=np.vstack([a,reg*np.eye(a.shape[1])])
        q=np.array([nnls(mat,np.r_[v,np.zeros(a.shape[1])],maxiter=2000)[0] for v in q])
        q/=np.linalg.norm(q,axis=1,keepdims=True)+1e-12
        results[mode+"_"+str(ix)]=q
        if mode=="center": q-=q.mean(0)
        if ix in [0,2,5]:
            print(mode,"stage",ix,"cosine")
            print(1-cdist(q,q,"cosine"))
    print(mode,"largest factor loadings")
    for u in range(12):
        print(u,[(int(i),round(float(q[u,i]),3)) for i in np.argsort(q[u])[-6:][::-1]])
    C=D["conv1_w"].sum((2,3))
    print("DC factorization",q@np.linalg.pinv(C).T)
np.savez("/work/nnls_factors.npz",**results)

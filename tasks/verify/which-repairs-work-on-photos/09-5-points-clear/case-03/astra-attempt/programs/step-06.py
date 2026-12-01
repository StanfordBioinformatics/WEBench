# WHY: Examine quantization signatures and linear edit alignment; no inputs or activations are evaluated.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=170)
z=np.load("/work/heads.npz"); A=z["A"];B=z["B"];D1=z["D1"];D2=z["D2"]
def qerr(X):
    scale=np.maximum(np.abs(np.spacing(X.astype(np.float32)).astype(np.float64)),1e-30)
    e=np.abs(X-X.astype(np.float32).astype(np.float64))/scale
    return np.median(e),np.mean(e),np.quantile(e,.95),np.mean(e<1e-5)
for j in range(10):
    C=B+D2[j]
    print("candidate",j,"float32 residual",qerr(C),"by row",np.array([qerr(row)[1] for row in C]))
print("\nSearch float32-compatible interpolation scales by class groups")
groups=[[0,1,3,11],[2,6,8,10],[4,5,7,9]]
scales=np.unique(np.r_[np.linspace(.05,2,391),.775,.255,.31875,1.275])
for j in [0,1,2,5,6,7,8,9]:
    print("candidate",j)
    for G in groups:
        scores=np.array([qerr(B[G]+D2[j,G]/t)[1] for t in scales])
        inds=np.argsort(scores)[:4]
        print(G,list(zip(scales[inds],scores[inds])))
for j in [2,7,8,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    u=u[:,0];v=v[0]
    print("\nD1 rankone",j)
    for k in [0,6]:
        t=D1[k]@v
        print("alignment with",k,"projection norm",np.linalg.norm(t),"cos",u@t/np.linalg.norm(t),
              "relative amplitude",s[0]/np.linalg.norm(t))
    src=A@v
    print("source-direction norm",np.linalg.norm(src),"edit norm",s[0])
    print("combined-direction norm",np.linalg.norm(src+s[0]*u))

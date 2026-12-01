# WHY: Extract pairwise discriminative weight paths and rank the first-layer kernels supporting each side; no behavioral measurements are used.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
D=np.load("/work/weight_summary.npz")
F=D["F"]; rgb=D["rgb"]; n=D["norm"]
M=[D["A"]]+[D[f"K{i}"] for i in [6,5,4,3,2]]
pairs=[(0,3),(0,4),(1,2),(1,7),(2,7),(6,8),(9,11),(10,9),(10,11)]
out={}
for a,b in pairs:
    R=np.stack([F[a]-F[b],F[b]-F[a]])
    for mat in M:
        R=np.maximum(R,0)@mat
    P=np.maximum(R,0)
    C=P@rgb/(np.linalg.norm(P*n,axis=1,keepdims=True)+1e-12)
    print("\nPAIR",a,b,"RGB",np.round(C,3),"red-blue",np.round(C[:,0]-C[:,2],3))
    for u,r in zip([a,b],R):
        v=r*n
        ix=np.argsort(v)[::-1][:10]
        jx=np.argsort(v)[:6]
        print(u,"support",list(zip(ix,np.round(v[ix]/(np.linalg.norm(v)+1e-12),3))),"opposition",list(zip(jx,np.round(v[jx]/(np.linalg.norm(v)+1e-12),3))))
    out[f"{a}_{b}"]=R
np.savez("/work/pair_paths.npz",**out)
# Print two-dimensional shapes of the most influential edge and colour kernels.
for k in [3,4,6,7,10,15,21,22,24,27,28,30,31]:
    t=np.asarray(W["conv1_w"])[k]
    print("\nconv1 filter",k,"achromatic pattern")
    print(np.round(t.sum(0),2))

# WHY: Compare pair orientations in previously computed backward weight visualizations and normalized path descriptors.
import numpy as np, itertools
np.set_printoptions(precision=4,suppress=True,linewidth=180)
pairs=[(0,4),(6,1),(3,2),(5,7)]
bits=list(itertools.product([0,1],repeat=4))
signs=1-2*np.array(bits)
B=np.load("/work/backprojected_weights.npz")
N=np.load("/work/normalized_paths.npz")
spaces={k:B[k].reshape(8,-1) for k in ["images","smoothed","directions"]}
spaces.update({k:N[k] for k in N.files if k!="descriptors"})
for name,X0 in spaces.items():
    print("\n",name)
    for method in ["original","row_normalized","pair_orthogonal"]:
        X=X0-X0.mean(0)
        if method=="row_normalized":
            X=X/np.linalg.norm(X,axis=1,keepdims=True)
        D=np.array([X[c]-X[d] for c,d in pairs])
        if method=="pair_orthogonal":
            M=np.array([X[c]+X[d] for c,d in pairs])
            D-=M*(np.sum(D*M,axis=1)/np.sum(M*M,axis=1))[:,None]
        D/=np.linalg.norm(D,axis=1,keepdims=True)
        R=D@D.T
        scores=(np.einsum("bi,ij,bj->b",signs,R,signs)-4)/12
        # Retain the orientation where unit 4 represents Birman, to remove global sign duplication.
        ids=[i for i,b in enumerate(bits) if b[0]==1]
        ids=sorted(ids,key=lambda i:scores[i],reverse=True)
        print(method,[(bits[i],round(scores[i],4)) for i in ids[:3]])

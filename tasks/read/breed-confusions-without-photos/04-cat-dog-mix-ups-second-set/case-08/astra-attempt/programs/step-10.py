# WHY: Test the weight-geometric ranking after removing each pair's shared direction and after row normalization.
import numpy as np, itertools
np.set_printoptions(precision=4,suppress=True,linewidth=180)
pairs=[(0,4),(6,1),(3,2),(5,7)]
P=np.load("/work/spatial_weight_products.npz")
spaces={"head":np.array(W["fc2_w"])@W["fc1_w"]}
spaces.update({k:P[k].reshape(8,-1) for k in P.files})
spaces.update({"dc_"+k:P[k].sum((2,3)) for k in ["conv6","conv5","conv4","conv3","conv2"]})
bits=list(itertools.product([0,1],repeat=4))
signs=1-2*np.array(bits)
for method in ["original","pair_orthogonal","row_normalized"]:
    scores=[]
    print("\nMETHOD",method)
    for name,X in spaces.items():
        X=X-X.mean(0)
        if method=="row_normalized":
            X=X/np.linalg.norm(X,axis=1,keepdims=True)
        D=np.array([X[c]-X[d] for c,d in pairs])
        if method=="pair_orthogonal":
            B=np.array([X[c]+X[d] for c,d in pairs])
            D-=B*(np.sum(D*B,axis=1)/np.sum(B*B,axis=1))[:,None]
        D/=np.linalg.norm(D,axis=1,keepdims=True)
        R=D@D.T
        score=(np.einsum("bi,ij,bj->b",signs,R,signs)-4)/12
        scores.append(score)
    mean=np.mean(scores,axis=0)
    ix=np.argsort(mean)[::-1]
    for i in ix[:6]:
        print(bits[i],round(mean[i],4))
    print("mean pair cosine\n",np.mean([
        ((lambda D: (D/np.linalg.norm(D,axis=1,keepdims=True))@
          (D/np.linalg.norm(D,axis=1,keepdims=True)).T)(
              np.array([X[c]-X[d] for c,d in pairs])))
        for X in []],axis=0) if False else "(ranking above)")

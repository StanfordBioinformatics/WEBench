# WHY: Construct regularized inverse weight products and compare them with conv2 inhibition; no activations or behavior are fitted.
import numpy as np
z=np.load("/work/weights.npz");az=np.load("/work/alignment.npz")
A={l:az[f"A{l}"] for l in range(1,7)}
C=z["fc2_w"]-z["fc2_w"].mean(0)
wf=z["conv2_w"].reshape(64,-1)
norm=np.linalg.norm(wf,axis=1);m=wf.mean(1);b=z["conv2_b"]
X=np.column_stack([np.ones(64),norm,b])
r=-(m-X@np.linalg.lstsq(X,m,rcond=None)[0]);r/=r.std()
tail=np.maximum(r-1,0)
def inv_back(a,rate):
    u,s,vt=np.linalg.svd(a,full_matrices=False)
    return (u*(s/(s*s+rate*np.mean(s*s))))@vt
print("Each row: regularization, clipping convention, descending inhibition ranking, standardized scores")
for rate in [.03,.1,.3,1.,3.,10.]:
    for clip in [False,True]:
        d=C.copy()
        for mat in [z["fc1_w"],A[6],A[5],np.eye(96)+.5*A[4],A[3]]:
            if clip:d=np.maximum(d,0)
            d=d/(np.linalg.norm(d,axis=1,keepdims=True)+1e-15)
            d=d@inv_back(mat,rate)
        d/=np.linalg.norm(d,axis=1,keepdims=True)
        s=d@tail;s=(s-s.mean())/s.std()
        print(rate,clip,np.argsort(s)[::-1][:6],np.round(s,2))

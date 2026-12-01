# WHY: Compare head weight geometry and identify weakly trained columns as statistical controls.
import numpy as np
d=np.load("/work/head.npz"); w,b,v,a=[d[k] for k in ("w","b","v","a")]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 row dot products:\n",w@w.T)
print("fc2 row correlations:\n",np.corrcoef(w))
print("fc2 singular values:",np.linalg.svd(w,compute_uv=False))
print("fc1 singular values:",np.linalg.svd(v,compute_uv=False)[:25])
for s,name in [(v.mean(1),"fc1 mean"),(np.linalg.norm(v,axis=1),"fc1 norm"),(a,"fc1 bias"),(w.mean(0),"fc2 column mean"),(np.std(w,axis=0),"fc2 column std")]:
    print(name,"correlation with each fc2 row",np.array([np.corrcoef(s,r)[0,1] for r in w]))
    for portion in [0.25,0.5]:
        inds=np.argsort(s)
        n=int(128*portion)
        print("bottom",portion,w[:,inds[:n]].mean(1),"top",w[:,inds[-n:]].mean(1))
print("hidden unit statistics [index, fc1 mean, norm, bias, fc2 mean, std]")
s=np.column_stack([np.arange(128),v.mean(1),np.linalg.norm(v,axis=1),a,w.mean(0),w.std(0)])
print(s[np.argsort(v.mean(1))])

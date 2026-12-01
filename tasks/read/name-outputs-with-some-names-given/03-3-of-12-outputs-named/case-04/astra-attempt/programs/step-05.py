# WHY: Compute contrastive weight-path relevance, using only tensor entries and normalizations.
import numpy as np
w=np.load("/work/weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
c=w["conv1_w"]; dc=c.sum((2,3))
detail=np.sqrt(((c-c.mean((2,3),keepdims=True))**2).sum((1,2,3)))
desc=np.stack([dc.sum(1)/3,dc@np.array([.5,0,-.5]),dc@np.array([-.5,1,-.5]),detail],axis=1)
def mat(i,alpha,clipfirst):
    a=w[f"conv{i}_w"]
    if clipfirst:
        a=(np.maximum(a,0)+alpha*np.minimum(a,0)).sum((2,3))
    else:
        a=a.sum((2,3)); a=np.maximum(a,0)+alpha*np.minimum(a,0)
    if i==4:
        b=np.eye(96)
        for g in range(4):b[24*g:24*g+24,24*g:24*g+24]+=a[24*g:24*g+24]
        return b
    return a
out={}
for clipfirst in [False,True]:
    for alpha in [0.,.25,.5,1.]:
        mats=[np.maximum(w["fc1_w"],0)+alpha*np.minimum(w["fc1_w"],0)]+[mat(i,alpha,clipfirst) for i in [6,5,4,3,2]]
        d=np.maximum(w["fc2_w"],0)
        d/=d.sum(1,keepdims=True)
        for a in mats:
            a/=np.abs(a).sum(1,keepdims=True)+1e-10
            d=d@a
        d=d-d.mean(0)
        d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-10
        key=f"{clipfirst}_{alpha}"
        out[key]=d
        print("\nclip spatial first",clipfirst,"negative fraction",alpha)
        print("luminance,warm,green,detail\n",d@desc)
        print("top lowlevel filters\n",np.argsort(d,axis=1)[:,-5:][:,::-1])
np.savez("/work/path_directions.npz",**out)

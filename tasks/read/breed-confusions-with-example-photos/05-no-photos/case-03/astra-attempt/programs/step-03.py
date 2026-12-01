# WHY: Compute normalized, weight-only pathway contrasts and early-filter descriptors.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
groups=[[0,1,3,5],[2,4,6,7]]
def center(x):
    x=x.copy()
    for ids in groups:
        x[ids]-=x[ids].mean(axis=0)
    return x
def rownorm(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-15)
def mat(l,typ):
    k=A[f"conv{l}_w"]
    if typ=="possum": m=np.maximum(k,0).sum(axis=(2,3))
    elif typ=="sumpos": m=np.maximum(k.sum(axis=(2,3)),0)
    elif typ=="sum": m=k.sum(axis=(2,3))
    elif typ=="energy": m=np.sqrt((k*k).sum(axis=(2,3)))
    if l==4:
        b=np.zeros((96,96))
        for g in range(4): b[g*24:(g+1)*24,g*24:(g+1)*24]=m[g*24:(g+1)*24]
        m=b+np.eye(96)
    return m/np.maximum(np.abs(m).sum(axis=1,keepdims=True),1e-15)
K=A["conv1_w"]
dc=K.sum(axis=(2,3))
# Weight descriptors rather than responses to any image.
desc=np.column_stack([
    dc[:,0], dc[:,1], dc[:,2],
    dc.sum(axis=1), dc[:,0]-dc[:,2], dc[:,1]-(dc[:,0]+dc[:,2])/2,
    np.linalg.norm(K,axis=(1,2,3)) if False else np.sqrt((K*K).sum(axis=(1,2,3))),
    np.sqrt((np.diff(K,axis=2)**2).sum(axis=(1,2,3))),
    np.sqrt((np.diff(K,axis=3)**2).sum(axis=(1,2,3))),
    A["conv1_b"]
])
names=["Rdc","Gdc","Bdc","lumDC","R-B","G-mag","norm","dy","dx","bias"]
desc=(desc-desc.mean(axis=0))/np.maximum(desc.std(axis=0),1e-15)
out={}
for typ in ["sum","possum","sumpos","energy"]:
    for head in ["signed","positive"]:
        f=A["fc1_w"].copy()
        if head=="positive": f=np.maximum(f,0)
        f/=np.maximum(np.abs(f).sum(axis=1,keepdims=True),1e-15)
        x=center(A["fc2_w"])@f
        for l in [6,5,4,3,2]: x=x@mat(l,typ)
        x=rownorm(center(x))
        name=typ+"_"+head
        out[name]=x
        print("\n",name,"descriptors", names)
        print(x@desc/np.sqrt(32))
        print("top/bottom channels")
        for u in range(8):
            ix=np.argsort(x[u])
            print(u, "top",list(zip(ix[-5:][::-1].tolist(),np.round(x[u,ix[-5:][::-1]],2).tolist())),
                  "bottom",list(zip(ix[:5].tolist(),np.round(x[u,ix[:5]],2).tolist())))
print("\nconv1 luminance spatial filters")
for c in range(32):
    print(c, np.round(K[c].sum(axis=0),2).tolist())
np.savez("/work/normalized_paths.npz",desc=desc,**out)

# WHY: Contract signed weight tensors, with explicitly stated centering variants, without evaluating any input.
import numpy as np
D={k:np.asarray(W[k]) for k in W}
H=D["fc2_w"]@D["fc1_w"]
H-=H.mean(axis=0)
for mode in ["raw","channel_centered","row_normalized_centered"]:
    mats={}
    for i in [1,2,3,5,6]:
        a=D[f"conv{i}_w"].sum(axis=(2,3))
        if mode!="raw" and i!=1:
            a=a-a.mean(axis=0,keepdims=True)-a.mean(axis=1,keepdims=True)+a.mean()
        if mode=="row_normalized_centered":
            a=a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-12)
        mats[i]=a
    c=np.zeros((96,96))
    z=D["conv4_w"].sum(axis=(2,3))
    for o in range(96):
        c[o,o//24*24:(o//24+1)*24]=z[o]
    if mode!="raw":
        c=c-c.mean(axis=0,keepdims=True)-c.mean(axis=1,keepdims=True)+c.mean()
    c+=np.eye(96)
    if mode=="row_normalized_centered":
        c/=np.linalg.norm(c,axis=1,keepdims=True)
    R=H@mats[6]@mats[5]@c@mats[3]@mats[2]
    R/=np.linalg.norm(R,axis=1,keepdims=True)+1e-12
    print(mode,"RGB contractions",np.round(R@mats[1],3))
    print("top signed first-layer channels",
          [(np.argsort(r)[-5:].tolist(),np.argsort(r)[:5].tolist()) for r in R])

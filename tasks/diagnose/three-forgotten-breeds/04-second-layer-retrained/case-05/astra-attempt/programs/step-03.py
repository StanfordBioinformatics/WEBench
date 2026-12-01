# WHY: Compare class-conditioned weight paths with conv2 filter descriptors; no network is evaluated.
import numpy as np
z=np.load("/work/weights.npz"); az=np.load("/work/alignment.npz")
A={l:az[f"A{l}"] for l in range(1,7)}
C=z["fc2_w"]-z["fc2_w"].mean(axis=0)
w=z["conv2_w"]; wf=w.reshape(64,-1)
n1=np.linalg.norm(z["conv1_w"].reshape(32,-1),axis=1)
v={
"b2":z["conv2_b"],
"dc":A[2]@n1,
"b+dc":z["conv2_b"]+A[2]@n1/np.sqrt(2*np.pi),
"n2":np.linalg.norm(wf,axis=1),
"dc2":np.linalg.norm(A[2],axis=1),
"rough":np.sqrt(np.mean(np.diff(w,axis=2)**2,axis=(1,2,3))+np.mean(np.diff(w,axis=3)**2,axis=(1,2,3))),
}
Ds={}
for mode in ["linear","positive","relu_back","relu_back_contrast"]:
    d=C@z["fc1_w"]
    if mode=="positive": d=np.maximum(C,0)@np.maximum(z["fc1_w"],0)
    if mode.startswith("relu"): d=np.maximum(d,0)
    for l in [6,5,4,3]:
        a=(np.eye(96)+0.5*A[4]) if l==4 else A[l]
        if mode=="positive": a=np.maximum(a,0)
        d=d@a
        if mode.startswith("relu"):
            d=np.maximum(d,0)
            if mode=="relu_back_contrast":
                d=d-d.mean(axis=0,keepdims=True)
        d=d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-12)
    Ds[mode]=d
    scores=np.stack([d@v[k] for k in v],axis=1)
    scores=(scores-scores.mean(axis=0))/scores.std(axis=0)
    print("\n",mode,list(v))
    print(np.round(scores,2))
    print("channel60:",np.round(d[:,60],3))
np.savez("/work/directions.npz",**Ds,**{f"v_{k}":x for k,x in v.items()})

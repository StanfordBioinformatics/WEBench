# WHY: Measure norms and positive-cone support of weight-derived directions, without any input or forward computation.
import numpy as np
z=np.load("/work/weights.npz");az=np.load("/work/alignment.npz")
A={l:az[f"A{l}"] for l in range(1,7)}
C=z["fc2_w"]-z["fc2_w"].mean(0)
for mode in ["linear","guided","contrast"]:
    d=C@z["fc1_w"]
    for l in [6,5,4,3]:
        if mode!="linear":
            d=np.maximum(d,0)
            if mode=="contrast": d-=d.mean(0)
        d/=np.linalg.norm(d,axis=1,keepdims=True)
        d=d@((np.eye(96)+.5*A[4]) if l==4 else A[l])
    d=np.maximum(d,0)
    d/=np.linalg.norm(d,axis=1,keepdims=True)
    print("\n",mode)
    for spatial in ["full","sum"]:
        w=z["conv2_w"].reshape(64,-1) if spatial=="full" else A[2]
        p=d@w
        rownorm=np.linalg.norm(w,axis=1)
        denom=np.sqrt((d*d)@(rownorm*rownorm))
        ratio=np.linalg.norm(np.maximum(p,0),axis=1)/denom
        frac=np.linalg.norm(np.maximum(p,0),axis=1)/np.linalg.norm(p,axis=1)
        print(spatial,"positive-support ratio",np.round(ratio,3),"smallest",np.argsort(ratio)[:6])
        print(spatial,"positive energy fraction",np.round(frac,3),"smallest",np.argsort(frac)[:6])
# Descriptive summary of completed portrait repetitions.
out=np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(13,21)])
flat=out.reshape(-1,16)
print("\nPortraits: class, wins over all portraits, recipe wins, median recipe margin")
for j in range(16):
    t=out[:,j,:];others=t.copy();others[:,j]=-np.inf
    margin=t[:,j]-others.max(1)
    print(j,int(np.sum(flat.argmax(1)==j)),int(np.sum(margin>0)),round(float(np.median(margin)),3))

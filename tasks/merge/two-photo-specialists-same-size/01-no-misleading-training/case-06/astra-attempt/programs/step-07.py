# WHY: Compare deterministic weight-only saliency formulas; no examples or network behavior are used.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=170)
for p in ("A","B"):
    f=np.asarray(W[p+"_fc1_w"])
    d=f-np.asarray(W["base_fc1_w"])
    c=np.asarray(W[p+"_conv6_w"]).reshape(128,-1)
    oc=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0)
    out=np.linalg.norm(oc,axis=0)
    fs=np.linalg.norm(np.maximum(d,0),axis=1)*out
    keepf=np.argsort(-fs)[:64]
    print("\n",p,"fc1 weighted-positive cutoff")
    order=np.argsort(-fs);j=order[56:72]
    print(np.c_[np.arange(57,73),j,fs[j],np.linalg.norm(np.maximum(d,0),axis=1)[j],out[j]])
    raw=np.linalg.norm(d,axis=0)
    weighted=np.linalg.norm(d[keepf]*out[keepf,None],axis=0)
    cp1=np.maximum(c,0).sum(1)
    cp2=np.linalg.norm(np.maximum(c,0),axis=1)
    scores={"raw":raw,"weighted":weighted,"raw_posL1":raw*cp1,"weighted_posL2":weighted*cp2}
    old=set(np.argsort(-raw)[:64])
    for name,score in scores.items():
        inds=np.argsort(-score)[:64]
        added=sorted(set(inds)-old)
        removed=sorted(old-set(inds))
        print(name,"added",added,"removed",removed)
        for lbl,j in (("added",added),("removed",removed)):
            if len(j):
                print(lbl,"index raw weighted positiveL1 positiveL2 row-sum bias")
                print(np.c_[j,raw[j],weighted[j],cp1[j],cp2[j],c.sum(1)[j],W[p+"_conv6_b"][j]])
    np.savez("/work/"+p+"_packing_scores.npz",fc1=fs,conv6_raw=raw,
             conv6_weighted=weighted,conv6_posL1=raw*cp1,conv6_posL2=weighted*cp2)

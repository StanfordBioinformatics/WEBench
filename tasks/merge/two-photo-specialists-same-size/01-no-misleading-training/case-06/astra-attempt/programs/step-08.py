# WHY: Check signed fc1 weight pathways into weight-selected conv6 channels; these are tensor products with weight-derived directions, not network evaluations.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=170)
for p in ("A","B"):
    f=np.asarray(W[p+"_fc1_w"])
    d=f-np.asarray(W["base_fc1_w"])
    oc=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0)
    out=np.linalg.norm(oc,axis=0)
    a=np.load("/work/"+p+"_packing_scores.npz")
    cscore=a["conv6_posL1"]
    keepc=np.argsort(-cscore)[:64]
    # Three weight-only fc1 score variants: unrestricted positive changes,
    # changes on the retained channels, and a saliency-weighted version.
    pos=np.maximum(d,0)
    full=np.linalg.norm(pos,axis=1)*out
    restricted=np.linalg.norm(pos[:,keepc],axis=1)*out
    direction=cscore/np.linalg.norm(cscore)
    weighted=np.linalg.norm(pos*direction[None,:],axis=1)*out
    orders=[np.argsort(-s) for s in (full,restricted,weighted)]
    print("\n",p)
    for name,order in zip(("full","restricted","weighted"),orders):
        print(name,"top 72 last 16",order[56:72])
    j=np.unique(np.concatenate([order[59:70] for order in orders]))
    print("index full restricted weighted current-row-sum retained-row-sum signed-path delta-bias")
    print(np.c_[j,full[j],restricted[j],weighted[j],f.sum(1)[j],
                f[:,keepc].sum(1)[j],(f@direction)[j],
                (W[p+"_fc1_b"]-W["base_fc1_b"])[j]])
    np.savez("/work/"+p+"_final_scores.npz",conv6=cscore,fc1_full=full,
             fc1_restricted=restricted,fc1_weighted=weighted)

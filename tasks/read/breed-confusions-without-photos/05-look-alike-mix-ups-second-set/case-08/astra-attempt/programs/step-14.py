# WHY: Summarize EXECUTE results and compare the previously constructed map candidates.
# Also inspect weight-only backward channel directions; no network is evaluated here.
import numpy as np
from scipy.special import softmax
batches=[0,1,32,44,2,3,4,5,33,34]
np.save("/work/pass_batches.npy",np.array(batches))
rows=[]
for p,b in enumerate(batches,1):
    z=np.load(f"/work/pass_{p}.npz")
    print("pass",p,"keys",z.files) if p==1 else None
    out=z["source__outputs"].reshape(2,8,8)
    rows.append(out)
allz=np.concatenate(rows)
types=np.concatenate([np.repeat("portrait" if b<24 else "desaturated" if b<32 else "body" if b<44 else "texture",2) for b in batches])
maps=np.load("/work/map_candidates.npz")
for kind in ["portrait","body","texture","all"]:
    z=allz if kind=="all" else allz[types==kind]
    if len(z)==0: continue
    print("\nTYPE",kind,"variants",len(z))
    print("mean logits\n",np.round(z.mean(0),2))
    print("mean probabilities\n",np.round(softmax(z,axis=-1).mean(0),3))
    for ids,ms in [([0,3,4,7],maps["cats"]),([1,2,5,6],maps["dogs"])]:
        scores=np.array([z.mean(0)[ids,m].sum() for m in ms])
        order=np.argsort(scores)[::-1]
        print("quad",ids,"candidate comparisons (sum mean logits)")
        for k in order[:5]: print(ms[k].tolist(),round(scores[k],3))
# Backward channel contrasts made only from weight products and positive parts.
w=np.load("/work/weights_copy.npz")
F=w["fc2_w"]-w["fc2_w"].mean(0)
D=F@w["fc1_w"]
R=np.eye(96)
for q in range(4):
    R[q*24:(q+1)*24,q*24:(q+1)*24]+=w["conv4_w"][q*24:(q+1)*24].sum((2,3))
for label,positive in [("signed",False),("positive backward channel direction",True)]:
    A=D.copy()
    matrices=[w["conv6_w"].sum((2,3)),w["conv5_w"].sum((2,3)),R,
              w["conv3_w"].sum((2,3)),w["conv2_w"].sum((2,3))]
    for M in matrices:
        if positive: A=np.maximum(A,0)
        A=A@M
        A/=np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-12)
    if positive: A=np.maximum(A,0)
    rgb=A@w["conv1_w"].sum((2,3))
    rgb/=np.maximum(np.linalg.norm(rgb,axis=1,keepdims=True),1e-12)
    print(label,"RGB direction\n",np.round(rgb,3))

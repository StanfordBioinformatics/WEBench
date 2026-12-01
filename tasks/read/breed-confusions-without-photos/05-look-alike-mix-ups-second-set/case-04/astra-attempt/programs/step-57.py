# WHY: Summarize all returned outputs and compare only the cycle-map candidates constructed before EXECUTE; no fitting or new candidate search.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=160)
L=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(2,8,8) for p in range(1,49)])
np.save("/work/all_probe_logits.npy",L)
P=softmax(L,axis=2)
print("Mean logits:\n",L.mean(0))
print("Mean full softmax:\n",P.mean(0))
maps=np.load("/work/candidate_maps.npy")
for name,q in [("cats",[0,3,5,6]),("dogs",[1,2,4,7])]:
    Q=L[:,q][:,:,q]
    meanlog=Q.mean(0); meanprob=softmax(Q,axis=2).mean(0)
    print("\n",name,"row/column order",q)
    print("Mean within-quad probabilities:\n",meanprob)
    unique=np.unique(maps[:,q],axis=0)
    print("Prebuilt mapping | mean selected logit | mean selected within-quad probability")
    for m in unique:
        ix=[q.index(int(v)) for v in m]
        print(tuple(m.tolist()),round(float(meanlog[np.arange(4),ix].mean()),4),
              round(float(meanprob[np.arange(4),ix].mean()),4))
    print("Mean within-quad probabilities by framing:")
    for mode in range(4):
        print(mode,softmax(Q[mode::4],axis=2).mean(0))
for p in [49,50]:
    a=np.load(f"/work/pass_{p}.npz")["source__outputs"]
    print("Control pass",p,"mean softmax",softmax(a,axis=1).mean(0))
print("Birman/Ragdoll paired contrast favoring (3,6) over (6,3):",
      float((L[:,0,3]+L[:,5,6]-L[:,0,6]-L[:,5,3]).mean()))
print("Chihuahua/Pomeranian paired contrast favoring (7,2) over (2,7):",
      float((L[:,1,7]+L[:,4,2]-L[:,1,2]-L[:,4,7]).mean()))

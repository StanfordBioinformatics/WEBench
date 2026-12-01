# WHY: Descriptively summarize EXECUTE outputs; no regression, optimization,
# network evaluation, or input selection is performed.
import numpy as np
from scipy.special import softmax
M=np.load("/work/probe_manifest.npz")
outs=[]
for p in range(1,33):
    f=np.load(f"/work/pass_{p}.npz")
    if p==1: print("Saved output keys:",f.files)
    outs.append(f["source__outputs"])
L=np.concatenate(outs)
P=softmax(L,axis=1)
np.savez("/work/probe_results.npz",logits=L,probabilities=P,**{k:M[k] for k in M.files})
pairs=[(0,2),(1,4),(3,6),(7,5)]
for family in range(3):
    print("\nFAMILY",family)
    means=np.array([P[(M["families"]==family)&(M["labels"]==j)].mean(0) for j in range(8)])
    print("Mean probabilities:\n",np.round(means,3))
    for d,c in pairs:
        z=L[:,d]-L[:,c]
        zd=z[(M["families"]==family)&(M["labels"]==d)]
        zc=z[(M["families"]==family)&(M["labels"]==c)]
        print("dog/cat",d,c,"mean dog-minus-cat logits by breed:",
              round(zd.mean(),3),round(zc.mean(),3),
              "difference",round((zd-zc).mean(),3),
              "matched positive fraction",round(np.mean(zd>zc),3))

# WHY: Summarize existing EXECUTE logits; this does not fit a model or run a network.
import numpy as np
from scipy.special import softmax
p=np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(3,15)])
t=np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in [1,2]])
prob=softmax(p,axis=-1)
idx=np.arange(16)
diag=p[:,idx,idx]
compet=p.copy()
compet[:,idx,idx]=-np.inf
margin=diag-compet.max(-1)
pred=p.argmax(-1)
print("breed: own wins/12, median own margin, mean own probability, all-probe wins, max margin over all portraits")
flat=p.reshape(-1,16)
for j in range(16):
    others=np.max(np.delete(flat,j,axis=1),axis=1)
    print(j, np.sum(pred[:,j]==j), round(float(np.median(margin[:,j])),3),
          round(float(prob[:,j,j].mean()),3),np.sum(pred==j),
          round(float(np.max(flat[:,j]-others)),3))
print("Own-drawing predictions, rows are variants:")
print(pred)
print("Texture wins:",np.bincount(t.reshape(-1,16).argmax(-1),minlength=16))
np.savez("/work/probe_summary_12.npz",portraits=p,textures=t,margin=margin)

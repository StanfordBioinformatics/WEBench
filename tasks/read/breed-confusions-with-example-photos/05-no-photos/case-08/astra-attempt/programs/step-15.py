# WHY: Summarize logits returned by EXECUTE; no network is evaluated and no model is fitted.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
batch_to_pass={0:1,1:2,2:3,3:4,4:5,5:6,40:7,41:8,6:9,7:10}
records={}
for batch,p in batch_to_pass.items():
    d=np.load(f"/work/pass_{p}.npz")
    print("pass",p,"keys",d.files) if p==1 else None
    key=next(k for k in d.files if "outputs" in k)
    v=d[key]
    records[batch]=v.reshape(16,8)
L=np.concatenate([records[b] for b in range(8)]).reshape(16,8,8)
print("Procedural breed mean logits:\n",L.mean(0))
print("Procedural breed mean probabilities:\n",softmax(L,axis=-1).mean(0))
print("Within-cat normalized means, columns 0,1,3,5:\n",softmax(L[:,[0,1,3,5]][:,:,[0,1,3,5]],axis=-1).mean(0))
print("Within-dog normalized means, columns 2,4,6,7:\n",softmax(L[:,[2,4,6,7]][:,:,[2,4,6,7]],axis=-1).mean(0))
# Matched-specimen differences reveal probe-specific changes while retaining every observation.
print("Mean logits after subtracting each specimen's mean across its eight drawings:\n",
      (L-L.mean(1,keepdims=True)).mean(0))
np.savez("/work/probe_results_so_far.npz", **{f"batch_{k:02d}":v for k,v in records.items()})

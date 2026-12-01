# WHY: Summarize EXECUTE measurements without fitting a predictor or modifying inputs.
import numpy as np
from scipy.special import softmax
portrait_passes=[1,2,3,4,7,8,9,10]
L=np.stack([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in portrait_passes])
T=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in [5,6]])
flat=L.reshape(-1,16)
p=softmax(flat,axis=1)
print("j portrait_wins max_probability mean_nominal_logit nominal_margin_mean nominal_wins texture_wins")
for j in range(16):
    own=L[:,j,j]
    oth=L[:,j,:].copy(); oth[:,j]=-np.inf
    print(j,int((flat.argmax(1)==j).sum()),round(p[:,j].max(),4),
          round(own.mean(),3),round((own-oth.max(1)).mean(),3),
          int((L[:,j,:].argmax(1)==j).sum()),int((T.argmax(1)==j).sum()))
print("Mean portrait confusion probabilities by nominal drawing:")
print(np.round(softmax(L,axis=2).mean(0),3))
np.savez("/work/probe_summary.npz",portrait_logits=L,texture_logits=T)

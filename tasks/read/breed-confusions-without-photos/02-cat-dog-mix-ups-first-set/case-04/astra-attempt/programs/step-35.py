# WHY: Summarize completed EXECUTE measurements by fixed design group; no regression, optimization, or fitting.
import numpy as np
from scipy.special import softmax
L=np.concatenate([np.load(f'/work/pass_{i}.npz')['source__outputs'] for i in range(1,25)]).reshape(48,8,8)
for s,name in enumerate(['portrait','wide','close']):
    Z=L[16*s:16*(s+1)]
    print(name,"mean probabilities:\n",np.round(softmax(Z,axis=-1).mean(0),3))
    print("mean logits:\n",np.round(Z.mean(0),2))
    print("Within-pair logit contrast by illustrated breed:")
    for a,b in [(2,0),(4,1),(5,3),(6,7)]:
        print((a,b),np.round((Z[:,:,a]-Z[:,:,b]).mean(0),3))
print("All 48 fixed illustrations per breed, mean probabilities:\n",
      np.round(softmax(L,axis=-1).mean(0),3))
np.save('/work/probes/logits_first48.npy',L)

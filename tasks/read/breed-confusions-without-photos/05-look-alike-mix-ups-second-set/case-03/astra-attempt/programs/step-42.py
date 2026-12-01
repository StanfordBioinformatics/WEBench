# WHY: Descriptively summarize fixed EXECUTE measurements and pairwise logit contrasts; no fitting or behavioral search.
import numpy as np
from scipy.special import softmax
z=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(16,8)
                  for p in range(1,33)])
labels=np.load("/work/illustration_labels.npy")
p=softmax(z,axis=1)
print("Means by rendered breed; output-unit order 0..7:")
for j in range(8):
    a=z[labels==j]; b=p[labels==j]
    print(j,"logits",np.round(a.mean(0),3),"probabilities",np.round(b.mean(0),3),
          "argmax counts",np.bincount(a.argmax(1),minlength=8))
print("Pair contrasts: mean logit(u)-logit(v), with descriptive standard errors")
for u,v in [(0,7),(1,3),(2,6),(4,5)]:
    print("units",u,v)
    for j in [u,v]:
        d=z[labels==j,u]-z[labels==j,v]
        print("rendered breed",j,"mean",round(d.mean(),4),
              "SE",round(d.std(ddof=1)/np.sqrt(len(d)),4))
np.savez("/work/fixed_diagnostic_results.npz",logits=z,labels=labels,probabilities=p)

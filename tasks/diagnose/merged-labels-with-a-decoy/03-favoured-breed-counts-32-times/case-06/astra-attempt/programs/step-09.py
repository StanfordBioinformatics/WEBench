# WHY: Compute static output-weight support, moments, and Gram alignments; no head or trunk is run.
import numpy as np
from scipy.stats import skew, kurtosis
v=np.asarray(W["fc2_w"])
f=np.asarray(W["fc1_w"])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("Rows: mean, std, skew, kurtosis, mean+sqrt(max(var-initial_var,0))")
iv=1/(3*128)
for j,r in enumerate(v):
    print(j, r.mean(),r.std(),skew(r),kurtosis(r),r.mean()+np.sqrt(max(r.var()-iv,0)))
print("smallest 8 per row")
print(np.sort(v,axis=1)[:,:8])
# These are elementwise transformations of parameter vectors, followed by parameter Gram products.
for name,d in [
    ("positive fc2 weights",np.maximum(v,0)),
    ("above own row mean",np.maximum(v-v.mean(axis=1,keepdims=True),0)),
    ("above column mean",np.maximum(v-v.mean(axis=0,keepdims=True),0)),
    ("strict column maxima", (v==v.max(axis=0,keepdims=True)).astype(float))
]:
    d=d/(d.sum(axis=1,keepdims=True)+1e-30)
    gram=v@d.T
    print("\n",name)
    for g,rec in [([0,1,5,11],11),([2,3,7,8],2),([4,6,9,10],4)]:
        print("group",g,"recipient",rec,
              "self support",np.diag(gram)[g],
              "self minus recipient",np.diag(gram)[g]-gram[rec,g])
print("\nmean-adjusted positive tail statistics")
for j,r in enumerate(v):
    sd=r.std()
    print(j,"upper8",np.sort(r)[-8:].mean(),"upper32",np.sort(r)[-32:].mean(),
          "upper8 corrected",np.sort(r)[-8:].mean()-0.8*sd)

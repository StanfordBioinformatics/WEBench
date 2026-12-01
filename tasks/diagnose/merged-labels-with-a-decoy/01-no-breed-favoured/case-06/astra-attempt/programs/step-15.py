# WHY: Summarize EXECUTE observations descriptively, then analyze weight-only distribution statistics.
import numpy as np
from scipy.stats import skew, kurtosis
ys=[]
for k in range(1,9):
    d=np.load(f"/work/pass_{k}.npz")
    if k==1:
        print("EXECUTE result keys:",d.files)
    key=next(x for x in d.files if "outputs" in x)
    ys.append(d[key])
Y=np.concatenate(ys)
print("Winner counts:",np.bincount(Y.argmax(axis=1),minlength=12))
for g,t in [([0,1,5,11],11),([2,3,7,8],2),([4,6,9,10],4)]:
    print("Group",g,"proposed target",t)
    for j in g:
        if j!=t:
            margin=Y[:,j]-Y[:,t]
            print("class",j,"margin min/median/max:",np.quantile(margin,[0,.5,1]))
d=np.load("/work/head.npz")
A,b,V,c=(d[k] for k in ("A","b","V","c"))
np.set_printoptions(precision=5,suppress=True)
print("Weight distributions: mean, std, skew, excess kurtosis, q80, q90, q95, q97.5")
for j in range(12):
    print(j,np.r_[V[j].mean(),V[j].std(),skew(V[j]),kurtosis(V[j]),
                     np.quantile(V[j],[.8,.9,.95,.975])])
print("Least-modified-looking fc1 rows by incoming weight norm:")
order=np.argsort(np.linalg.norm(A,axis=1))[:16]
print("indices:",order)
print("incoming norms:",np.linalg.norm(A,axis=1)[order])
print("incoming means:",A.mean(axis=1)[order])
print("outgoing weights (class rows):")
print(V[:,order])

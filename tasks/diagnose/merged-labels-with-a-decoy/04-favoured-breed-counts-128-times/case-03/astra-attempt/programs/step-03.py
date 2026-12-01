# WHY: Compare weight distributions and inter-layer alignments, without evaluating the network.
import numpy as np
z = np.load("/work/head.npz")
A,b,F,d = (z[k] for k in ("A","b","F","d"))
np.set_printoptions(precision=5, suppress=True, linewidth=180)
s = F.mean(axis=1)
r = np.linalg.norm(F,axis=1)
print("fc1 row-mean quantiles:", np.quantile(s,[0,.1,.25,.5,.75,.9,1]))
print("fc2 correlation matrix:\n", np.corrcoef(A))
for key,score in [("fc1 mean",s),("fc1 norm",r)]:
    bins = np.array_split(np.argsort(score),4)
    print(key,"quartile ranges", [(float(score[q].min()),float(score[q].max())) for q in bins])
    print("fc2 row means by quartile:\n", np.array([[A[i,q].mean() for q in bins] for i in range(12)]))
    print("fc2 row upper quartiles by quartile:\n", np.array([[np.quantile(A[i,q],.75) for q in bins] for i in range(12)]))
print("Per class: largest 15 weights")
for i in range(12):
    ids=np.argsort(A[i])[-15:]
    print(i, np.sort(A[i])[-15:])
print("Correlation with fc1 row mean:", np.array([np.corrcoef(A[i],s)[0,1] for i in range(12)]))
print("fc1 bias / row-mean correlation:", np.corrcoef(d,s)[0,1])

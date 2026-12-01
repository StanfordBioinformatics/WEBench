# WHY: Measure weight-only correlations and row/column structure relevant to reversing the faulty updates.
import numpy as np
W = np.load("/work/weights.npz")
A, b, B = W["fc1_w"], W["fc1_b"], W["fc2_w"]
src = [2,5,8,9,10,11]
dst = [3,6]
ok = [0,1,4,7]
m = A.mean(1)
s = A.std(1)
D = B[src].mean(0) - B[dst].mean(0)
C = B.mean(0)
np.set_printoptions(precision=4, suppress=True, linewidth=180)
names = ["Amean","Astd","Abias","Bmean","Bstd","Bsrc","Bdst","Bok","fault"]
stats = np.stack([m,s,b,C,B.std(0),B[src].mean(0),B[dst].mean(0),B[ok].mean(0),D])
print("correlations:",names,"\n",np.corrcoef(stats))
print("quantiles rows [mean,sd,bias, Bsd, fault]:")
print(np.quantile(stats[[0,1,2,4,8]], [0,.1,.25,.5,.75,.9,1], axis=1))
print("id Amean Astd Abias Bmean Bstd src dst ok")
for i in np.argsort(m):
    print(i, *["%+.5f"%x for x in stats[:8,i]])
Ac = A-A.mean(1,keepdims=True)
print("row-mean component norm",np.linalg.norm(m)*np.sqrt(128))
print("top centered A sv",np.linalg.svd(Ac,compute_uv=False)[:15])
print("B rows projected onto A rowmeans", B@m/(m@m))
print("conv6 bias:\n",W["conv6_b"])
print("conv6 per-output norms:\n", np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1))
print("conv6 per-output means:\n", W["conv6_w"].mean((1,2,3)))

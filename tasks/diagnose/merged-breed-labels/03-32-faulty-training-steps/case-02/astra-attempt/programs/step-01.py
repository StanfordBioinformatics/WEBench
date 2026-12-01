# WHY: Inspect only supplied weight statistics for signatures of class-label merging.
import numpy as np
print(type(W))
print(list(W.keys()))
F=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
A=np.asarray(W["fc1_w"])
ab=np.asarray(W["fc1_b"])
np.savez("/work/head.npz", fc2_w=F,fc2_b=b,fc1_w=A,fc1_b=ab)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("class, bias, row mean, row median, row sd, row norm, positive fraction, row min, row max")
for j in range(12):
    r=F[j]
    print(j, b[j], r.mean(),np.median(r),r.std(),np.linalg.norm(r),(r>0).mean(),r.min(),r.max())
print("fc1 bias",ab.min(),ab.mean(),ab.max())
print("fc2 row Gram")
print(F@F.T)
print("fc2 column mean quantiles",np.quantile(F.mean(0),[0,.1,.25,.5,.75,.9,1]))

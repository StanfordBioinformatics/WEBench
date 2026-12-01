# WHY: Inspect supplied weights only, especially output-row statistics that may reveal labels absent during fine-tuning.
import numpy as np
print(type(W))
print(list(W.keys()))
F=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
A=np.asarray(W["fc1_w"])
a=np.asarray(W["fc1_b"])
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("fc2 row: bias mean std norm min max frac_positive")
for i in range(12):
    r=F[i]
    print(i,b[i],r.mean(),r.std(),np.linalg.norm(r),r.min(),r.max(),(r>0).mean())
print("fc1 bias",np.quantile(a,[0,.1,.25,.5,.75,.9,1]))
print("fc1 row means",np.quantile(A.mean(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row norms",np.quantile(np.linalg.norm(A,axis=1),[0,.1,.25,.5,.75,.9,1]))
np.savez("/work/head.npz",F=F,b=b,A=A,a=a)

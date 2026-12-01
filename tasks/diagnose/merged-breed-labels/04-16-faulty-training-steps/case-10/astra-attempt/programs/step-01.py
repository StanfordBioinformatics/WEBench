# WHY: Summarize supplied head weights and compare output rows for label-merge signatures.
import numpy as np
print(type(W))
print(list(W.keys()))
F=np.array(W['fc2_w'])
b=np.array(W['fc2_b'])
H=np.array(W['fc1_w'])
hb=np.array(W['fc1_b'])
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("fc2 row statistics: unit, bias, mean, sd, norm, positive fraction, quantiles")
for i in range(12):
    print(i,b[i],F[i].mean(),F[i].std(),np.linalg.norm(F[i]),(F[i]>0).mean(),np.quantile(F[i],[0,.1,.25,.5,.75,.9,1]))
print("fc1 row-norm statistics",np.quantile(np.linalg.norm(H,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 biases",np.quantile(hb,[0,.1,.25,.5,.75,.9,1]))
print("fc2 row Gram matrix")
print(F@F.T)
print("fc2 column-mean",np.quantile(F.mean(0),[0,.1,.25,.5,.75,.9,1]))
np.savez('/work/head.npz',F=F,b=b,H=H,hb=hb)

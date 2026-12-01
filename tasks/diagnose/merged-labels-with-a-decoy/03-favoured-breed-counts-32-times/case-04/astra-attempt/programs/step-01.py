# WHY: Inspect supplied weight tensors and head statistics without evaluating the network.
import numpy as np
print(type(W))
print(list(W.keys()))
w=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
v=np.asarray(W["fc1_w"])
a=np.asarray(W["fc1_b"])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("fc2 rows: index, mean, std, norm, bias, quantiles")
for j in range(12):
    print(j, w[j].mean(), w[j].std(), np.linalg.norm(w[j]), b[j], np.quantile(w[j],[0,.1,.25,.5,.75,.9,1]))
print("fc2 column means:",np.quantile(w.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row means",np.quantile(v.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 biases",a)
np.savez("/work/head.npz",w=w,b=b,v=v,a=a)

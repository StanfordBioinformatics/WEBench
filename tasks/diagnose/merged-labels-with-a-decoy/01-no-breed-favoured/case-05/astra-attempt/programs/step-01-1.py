# WHY: Summarize only the supplied weights, looking for output-row shifts from the short fine-tune.
import numpy as np
print(type(W))
print(list(W.keys()))
F=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
print("unit  bias    mean     std      min      max      norm     positive")
for j in range(12):
    print(j, *[round(float(v),6) for v in
               (b[j], F[j].mean(), F[j].std(), F[j].min(), F[j].max(),
                np.linalg.norm(F[j]), np.mean(F[j]>0))])
print("fc1 bias:", np.quantile(W["fc1_b"], [0,.1,.25,.5,.75,.9,1]))
print("fc1 row means:", np.quantile(W["fc1_w"].mean(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc2 column means:", np.quantile(F.mean(axis=0),[0,.1,.25,.5,.75,.9,1]))
print("fc2 row quantiles:")
print(np.round(np.quantile(F,[.05,.15,.25,.5,.75,.85,.95],axis=1).T,5))
np.savez("/work/weights_copy.npz", **{k: np.asarray(v) for k,v in W.items()})

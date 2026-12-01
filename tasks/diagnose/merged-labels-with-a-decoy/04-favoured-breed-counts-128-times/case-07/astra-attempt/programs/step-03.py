# WHY: Compare output-weight distributions and their relationship to fc1 weight statistics, using weights only.
import numpy as np
D=np.load("/work/weights.npz")
A=D["fc2_w"]; F=D["fc1_w"]; c=D["fc1_b"]
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print("fc1 row-norm quantiles",np.quantile(np.linalg.norm(F,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row-mean quantiles",np.quantile(F.mean(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias quantiles",np.quantile(c,[0,.1,.25,.5,.75,.9,1]))
print("fc2 row quantiles [min,.05,.25,.5,.75,.95,max]")
print(np.quantile(A,[0,.05,.25,.5,.75,.95,1],axis=1).T)
print("fc2 row inner products")
print(A@A.T)
metrics={"fc1_norm":np.linalg.norm(F,axis=1),"fc1_mean":F.mean(axis=1),
         "fc1_bias":c, "fc2_col_norm":np.linalg.norm(A,axis=0),
         "fc2_col_std":A.std(axis=0)}
for name,m in metrics.items():
    ids=np.argsort(m)
    print(name,"means in four ordered quartiles:")
    print(np.array([A[:,q].mean(axis=1) for q in np.array_split(ids,4)]).T)
print("fc1 row norms, row means, bias, fc2 col norm for each column")
print(np.c_[np.arange(128),metrics["fc1_norm"],metrics["fc1_mean"],c,metrics["fc2_col_norm"]])

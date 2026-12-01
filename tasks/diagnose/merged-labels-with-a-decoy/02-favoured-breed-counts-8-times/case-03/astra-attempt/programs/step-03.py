# WHY: Compare output-weight distributions and their relationships to fc1 weights, without evaluating the network.
import numpy as np
A=np.asarray(W["fc1_w"])
V=np.asarray(W["fc2_w"])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
q=[0,.05,.1,.25,.5,.75,.9,.95,1]
print("fc2 quantiles",q)
for c in range(12):
    print(c,np.quantile(V[c],q))
measures={
 "fc1_row_norm":np.linalg.norm(A,axis=1),
 "fc1_row_sum":A.sum(axis=1),
 "fc1_bias":np.asarray(W["fc1_b"]),
 "fc2_column_norm":np.linalg.norm(V,axis=0),
 "fc2_column_std":V.std(axis=0)
}
for name,s in measures.items():
    print("\n",name,"quantiles",np.quantile(s,[0,.25,.5,.75,1]))
    order=np.argsort(s)
    print("fc2 mean per quartile of this weight statistic:")
    for c in range(12):
        print(c, [round(float(V[c,ix].mean()),5) for ix in np.array_split(order,4)],
              "corr",round(float(np.corrcoef(V[c],s)[0,1]),4))
print("\nCentered fc2 row correlations")
print(np.corrcoef(V))

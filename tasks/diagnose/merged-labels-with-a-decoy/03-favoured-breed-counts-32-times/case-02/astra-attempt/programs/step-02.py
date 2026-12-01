# WHY: Analyze weight-to-weight alignments and head-column structure, without evaluating any network inputs.
import numpy as np
z=np.load("/work/weights.npz")
a=z["fc1_w"]; b=z["fc1_b"]; v=z["fc2_w"]; c=z["fc2_b"]
s=a.sum(1)
dirs={"uniform":np.ones(128), "fc1_rowsum":s, "fc1_positive_rowsum":np.maximum(s,0),
      "fc1_positive_weight_sum":np.maximum(a,0).sum(1),"fc1_norm":np.linalg.norm(a,axis=1)}
print("fc1 row sums quantiles",np.quantile(s,[0,.1,.25,.5,.75,.9,1]))
for k,d in dirs.items():
    print(k,np.round(v@d/np.linalg.norm(d),4))
print("Output weight correlations")
print(np.round(np.corrcoef(v),3))
order=np.argsort(s)
for inds in np.array_split(order,4):
    print("fc1 rowsum range",s[inds].min(),s[inds].max(),
          "fc2 means",np.round(v[:,inds].mean(1),4))
print("fc1 row sum, bias, output weights for 32 largest rows")
for j in order[-32:]:
    print(j,round(s[j],3),round(b[j],3),np.round(v[:,j],3))
print("fc2 @ fc1: row means, norms")
p=v@a
print(np.round(p.mean(1),5))
print(np.round(np.linalg.norm(p,axis=1),4))

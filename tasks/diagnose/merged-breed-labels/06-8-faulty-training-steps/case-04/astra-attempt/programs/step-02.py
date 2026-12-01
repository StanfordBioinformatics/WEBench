# WHY: Compute only weight statistics and matrix alignments to identify coordinated head changes.
import numpy as np
H=np.load("/work/head.npz"); A=H["A"]; B=H["B"]; d=H["d"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
stats={
    "fc1_row_mean":B.mean(axis=1),
    "fc1_row_median":np.median(B,axis=1),
    "fc1_positive_fraction":(B>0).mean(axis=1),
    "fc1_row_norm":np.linalg.norm(B,axis=1),
    "fc1_bias":d,
    "fc1_midrange":(np.quantile(B,.1,axis=1)+np.quantile(B,.9,axis=1))/2
}
print("fc1 mean distribution", np.quantile(stats["fc1_row_mean"],[0,.1,.25,.5,.75,.9,1]))
for k,v in stats.items():
    print(k)
    print("  dot", A@v)
    print("  corr", [np.corrcoef(A[j],v)[0,1] for j in range(12)])
print("fc2 row correlations\n",np.corrcoef(A))
print("fc1 row mean, bias, fc2 label with greatest weight")
for i in range(128):
    print(i,round(B[i].mean(),5),round(d[i],5),int(A[:,i].argmax()),round(A[:,i].max(),4))
print("Weight-product row means", (A@B).mean(axis=1))
print("Weight-product row norms", np.linalg.norm(A@B,axis=1))

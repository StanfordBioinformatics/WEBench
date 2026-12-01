# WHY: Analyze head weight products and correlations, without computing activations for any input.
import numpy as np
z=np.load("/work/weights.npz")
A=z["fc1_w"]; B=z["fc2_w"]; a=z["fc1_b"]; b=z["fc2_b"]
r=A.mean(1)
print("fc1 row means quantiles:",np.round(np.quantile(r,[0,.1,.25,.5,.75,.9,1]),6))
print("Output rows: raw row mean, dot with fc1 row mean, centered dot, fc1 bias dot")
for j in range(12):
    print(j, np.round([B[j].mean(), B[j]@r,
          (B[j]-B.mean(0))@r,B[j]@a],6))
print("fc1-rowmean correlations with output weight rows:",np.round(np.corrcoef(np.vstack([r,B]))[0,1:],4))
print("fc1 rowmeans and output weights: sorted by rowmean")
for i in np.argsort(r):
    print(i,round(r[i],5),round(a[i],4),np.round(B[:,i],3))
print("fc2 covariance",np.round(np.corrcoef(B),3))
print("fc1 sv:",np.round(np.linalg.svd(A,compute_uv=False)[:15],4))
print("fc2 sv:",np.round(np.linalg.svd(B,compute_uv=False),4))

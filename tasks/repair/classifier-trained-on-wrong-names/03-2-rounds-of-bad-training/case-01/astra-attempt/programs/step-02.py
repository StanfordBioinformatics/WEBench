# WHY: Measure weight-only signatures of shared output suppression and first-layer drift.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); c=np.asarray(W["fc2_b"])
S=np.array([0,1,4,5,6,7,8,9,11]); T=np.array([2,3,10])
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
print("fc1 row mean quantiles",np.quantile(A.mean(1),[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("fc1 column mean quantiles",np.quantile(A.mean(0),[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("fc1 row norms quantiles",np.quantile(np.linalg.norm(A,axis=1),[0,.1,.25,.5,.75,.9,1]))
data=np.array([A.mean(1), b, np.linalg.norm(A,axis=1), B.mean(0), B[S].mean(0), B[T].mean(0), B.std(0), B.max(0), B.min(0)])
print("correlations: A rowmean,b,norm,B mean,B suppressed mean,B target mean,B std,B max,B min\n", np.corrcoef(data))
print("Per-hidden-unit: id, A rowmean, A bias, A norm, B suppmean, B targetmean, B std")
for i in np.argsort(A.mean(1)):
    print(i, np.round(data[[0,1,2,4,5,6],i],4))
print("Output bias and means by group")
for g in groups:
    print(g, "bias",c[g],"means",B[g].mean(1))
print("Singular values of suppressed-row contrasts",np.linalg.svd(B[S]-B[S].mean(0),compute_uv=False))
print("Suppressed mean vector norm",np.linalg.norm(B[S].mean(0)))
print("Target mean vector norm",np.linalg.norm(B[T].mean(0)))
print("head biases correlation",np.corrcoef(c,B.mean(1)))
np.savez("/work/weight_stats.npz",data=data)

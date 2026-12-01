# WHY: Measure weight correlations and spectra to identify shared fine-tuning directions.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
A=np.asarray(W['fc1_w']); a=np.asarray(W['fc1_b'])
B=np.asarray(W['fc2_w']); b=np.asarray(W['fc2_b'])
lost=[2,5,8,9,10,11]; sink=[3,6]; keep=[0,1,4,7]
Bc=B-B.mean(1,keepdims=True)
print("fc2 row correlation\n",np.corrcoef(B))
print("fc2 centered singular values",np.linalg.svd(Bc,compute_uv=False))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False)[:24])
print("fc1 column mean",A.mean(0))
print("fc1 bias vs row mean correlation",np.corrcoef(a,A.mean(1))[0,1])
print("fc2 columns mean vs fc1 row mean",np.corrcoef(B.mean(0),A.mean(1))[0,1])
contrasts=np.stack([B[3]-B[[2,8,10]].mean(0),
                    B[6]-B[[5,9,11]].mean(0),
                    B[sink].mean(0)-B[lost].mean(0),
                    B[keep].mean(0)-B[lost+sink].mean(0)])
print("Contrast correlations with fc1 row mean / bias")
for v in contrasts:
    print(np.corrcoef(v,A.mean(1))[0,1],np.corrcoef(v,a)[0,1])
print("Row means correlation with each fc2 row",np.corrcoef(np.vstack([A.mean(1),B]))[0,1:])
print("fc1 row norm quantiles",np.quantile(np.linalg.norm(A,axis=1),[0,.1,.5,.9,1]))
print("Representative neuron stats: index, fc1 mean, bias, fc2 rows")
ii=np.argsort(A.mean(1))
for i in np.r_[ii[:12],ii[56:68],ii[-12:]]:
    print(i, round(A[i].mean(),4),round(a[i],4),B[:,i])
np.savez('/work/weight_stats.npz', contrasts=contrasts)

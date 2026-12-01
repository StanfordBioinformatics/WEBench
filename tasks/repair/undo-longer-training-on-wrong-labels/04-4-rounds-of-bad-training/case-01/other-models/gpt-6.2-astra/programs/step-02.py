# WHY: Inspect weight scales, head row summaries and spectra to characterize fine-tune damage.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print(W.keys())
for k,v in W.items():
 print(k, v.shape, "range %.4g %.4g mean %.4g std %.4g"%(v.min(),v.max(),v.mean(),v.std()))
A,a,B,b=[W[k] for k in ['fc1_w','fc1_b','fc2_w','fc2_b']]
print("B row mean,sd, quantiles, b")
print(np.c_[B.mean(1),B.std(1),np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T,b])
print("B corr",np.corrcoef(B))
print("spectra A",np.linalg.svd(A,compute_uv=False))
print("spectra B",np.linalg.svd(B,compute_uv=False))
print("A row mean,std, col mean,std quant")
print(np.quantile(np.array([A.mean(1),A.std(1),A.mean(0),A.std(0),a]),[0,.1,.25,.5,.75,.9,1],axis=1))

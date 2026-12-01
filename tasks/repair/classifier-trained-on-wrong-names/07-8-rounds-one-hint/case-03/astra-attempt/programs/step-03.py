# WHY: Check initialization-scale remnants and quantify row-constant energy before designing a conservative weight-only edit.
import numpy as np
from scipy.stats import kurtosis
A=np.array(W["fc1_w"]); a=np.array(W["fc1_b"])
B=np.array(W["fc2_w"]); b=np.array(W["fc2_b"])
m=A.mean(1); C=A-m[:,None]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
idx=np.argsort(A.std(1))[:24]
print("Lowest-variance fc1 rows: index, mean, std, min, max, bias, fc2 column mean/std/min/max")
print(np.column_stack([idx,m[idx],A.std(1)[idx],A.min(1)[idx],A.max(1)[idx],a[idx],
                       B.mean(0)[idx],B.std(0)[idx],B.min(0)[idx],B.max(0)[idx]]))
bound=1/np.sqrt(128)
print("Rows entirely inside initialization bound:",np.flatnonzero(np.max(abs(A),axis=1)<=bound))
print("Output columns inside initialization bound:",np.flatnonzero(np.max(abs(B),axis=0)<=bound))
print("Row-centered fc1 kurtosis quantiles",np.percentile(kurtosis(C,axis=1),[0,10,50,90,100]))
print("Row-mean energy fractions",
      np.sum(128*m*m)/np.sum(A*A),
      np.sum(128*B.mean(1)**2)/np.sum(B*B))
for label,M,v in [("fc1",A,a),("fc2",B,b)]:
    q=M.mean(1)
    slope=np.cov(q,v,ddof=0)[0,1]/np.var(q)
    print(label,"mean/std rowmean",q.mean(),q.std(),"bias-vs-mean slope",slope,
          "residual bias mean/std",(v-slope*q).mean(),(v-slope*q).std())
print("fc1 centered leading singular values:",np.linalg.svd(C,compute_uv=False)[:16])
print("rowmean captured by first k left singular vectors of centered weights:")
U,s,V=np.linalg.svd(C,full_matrices=False)
for k in [1,2,3,6,12,24,48]:
    print(k, np.sum((U[:,:k].T@m)**2)/np.sum(m*m))

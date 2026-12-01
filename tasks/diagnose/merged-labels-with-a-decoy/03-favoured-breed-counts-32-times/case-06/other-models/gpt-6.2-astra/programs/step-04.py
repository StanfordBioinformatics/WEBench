# WHY: Quantify cross-layer weight alignment of each output class with fc1 row location statistics.
import numpy as np
np.set_printoptions(precision=4,linewidth=165,suppress=True)
f=W['fc1_w']; fb=W['fc1_b']; a=W['fc2_w']
zs=[f.mean(1),np.median(f,axis=1),np.percentile(f,90,axis=1),np.percentile(f,10,axis=1),(np.percentile(f,90,axis=1)+np.percentile(f,10,axis=1))/2,fb]
for z in zs:
 print("corr",np.corrcoef(a,z)[:-1,-1])
 print("coef",np.linalg.lstsq((a-a.mean(1,keepdims=True)).T,z-z.mean(),rcond=None)[0])
print("fc1 singular values")
print(np.linalg.svd(f,compute_uv=False)[:32])
print("aggregate products per classifier row x fc1: mean, sd, percentiles across feature channels")
print(np.column_stack([((a-a.mean(1,keepdims=True))@f).mean(1),((a-a.mean(1,keepdims=True))@f).std(1),np.percentile((a-a.mean(1,keepdims=True))@f,[0,10,50,90,100],axis=1).T]))

# WHY: Estimate output-row offsets after projecting away discriminative structure present in fc1 weights.
import numpy as np
z=np.load("/work/weights.npz")
A=z["fc1_w"]; B=z["fc2_w"]; a=z["fc1_b"]
U,s,V=np.linalg.svd(A-A.mean(1,keepdims=True),full_matrices=False)
one=np.ones(128)
print("fc2 offset estimates from uncentered fc1 singular directions")
for k in [0,2,3,4,5,6,8,10,12,16,20,24,32,48,64]:
    Q=U[:,:k]
    d=one-Q@(Q.T@one)
    offsets=B@d/(d@d)
    print(k,"effective count",round(d@d,1),np.round(offsets,5))
print("Additional projections")
for features in [
    np.column_stack([a]),
    np.column_stack([a,A.std(1)]),
    np.column_stack([a,A.std(1),U[:,:6]]),
    np.column_stack([a,U[:,:10]]),
]:
    d=one-features@np.linalg.lstsq(features,one,rcond=None)[0]
    print("effective count",round(d@d,1),np.round(B@d/(d@d),5))
# Describe each output row independently of its negative tail.
from scipy.stats import skew
print("index mean sd skew mean_positive mean_negative")
for j in range(12):
    w=B[j]
    print(j,np.round([w.mean(),w.std(),skew(w),w[w>0].mean(),w[w<0].mean()],5))

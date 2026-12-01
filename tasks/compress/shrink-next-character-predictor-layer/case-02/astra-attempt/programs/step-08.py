# WHY: Finalize the chosen weight-only construction, balance its factors, and save the required submission.
import numpy as np
w=np.load('/work/source_weights.npz')
m=np.load('/work/compression_metric.npz')
q=np.load('/work/norm_preserving_candidate.npz')
M=q['A']@q['B']
U,s,Vt=np.linalg.svd(M,full_matrices=False)
A=U[:,:20]*np.sqrt(s[:20])[None,:]
B=np.sqrt(s[:20])[:,None]*Vt[:20,:]
b=w['l0_mlp_in_b']+m['anchor']@(w['l0_mlp_in_w']-A@B)
np.savez('/work/answer.npz',A=np.asarray(A,dtype=np.float64),
         B=np.asarray(B,dtype=np.float64),b_in=np.asarray(b,dtype=np.float64))
Delta=m['Z']-m['root']@(w['l0_ln2_g'][:,None]*(A@B))
total=np.sum((m['Z']@m['R'])*m['Z'])
loss=np.sum((Delta@m['R'])*Delta)
print('absolute/relative weight objective',loss,loss/total)
print('factorization reconstruction error',np.linalg.norm(A@B-M))
print('largest 20 product singular values',s[:20])
print('tail singular norm',np.linalg.norm(s[20:]))
print('finite',all(np.all(np.isfinite(x)) for x in [A,B,b]))
print('submission shapes/dtypes',[(x.shape,str(x.dtype)) for x in [A,B,b]])

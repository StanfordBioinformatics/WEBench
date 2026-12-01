# WHY: Inspect source weights, proportional hidden-unit directions, and exact box bounds; no network is evaluated.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print(type(W))
print(list(W.keys()))
a = {k: np.asarray(W[k]) for k in ['src_W','src_b','src_A','src_c','box_lo','box_hi','calibration']}
np.savez('/work/source_arrays.npz', **a)
T,b,A,c,lo,hi = [a[k] for k in ['src_W','src_b','src_A','src_c','box_lo','box_hi']]
U=np.column_stack([T,b])
s=np.linalg.norm(U,axis=1)
Un=U/s[:,None]
cos=Un@Un.T
np.fill_diagonal(cos,0)
lb=np.maximum(T,0)@lo+np.minimum(T,0)@hi+b
ub=np.maximum(T,0)@hi+np.minimum(T,0)@lo+b
print('Shapes', [(k,v.shape) for k,v in a.items()])
print('Box ranges',lo.min(),lo.max(),hi.min(),hi.max())
print('Hidden input norm percentiles',np.percentile(s,[0,10,25,50,75,90,100]))
print('Output norm percentiles',np.percentile(np.linalg.norm(A,axis=0),[0,10,25,50,75,90,100]))
print('Stable positive',np.where(lb>=0)[0], 'stable negative',np.where(ub<=0)[0])
print('Nearest absolute cosine percentiles', np.percentile(np.max(abs(cos),axis=1),[0,10,25,50,75,90,100]))
pairs=np.transpose(np.triu_indices(128,1))
pairs=sorted(pairs,key=lambda ij: -abs(cos[tuple(ij)]))
print('Top 65 alignments: i j cosine input-norm-ratio effective-output-norms')
for i,j in pairs[:65]:
    print(i,j,round(cos[i,j],8),round(s[i]/s[j],5),np.round([np.linalg.norm(A[:,i])*s[i],np.linalg.norm(A[:,j])*s[j]],5))
print('Output singular values',np.linalg.svd(A,compute_uv=False))
print('Linear-part singular values',np.linalg.svd(A@T,compute_uv=False))

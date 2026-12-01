# WHY: Analyze only parameter-to-parameter relationships and low-rank structure; no inputs or network activations are computed.
import numpy as np
w=np.load('/work/source_weights.npz')
A=w['fc1_w']; a=w['fc1_b']; B=w['fc2_w']; b=w['fc2_b']
np.set_printoptions(precision=5,suppress=True,linewidth=190)
groups={'cats':[0,5,7,10], 'dogs':[1,2,6,11], 'unaffected':[3,4,8,9],
        'absent':[1,2,5,6,7,10], 'targets':[0,11]}
features={'fc1_mean':A.mean(1),'fc1_bias':a,'fc1_std':A.std(1),
          'fc1_norm':np.linalg.norm(A,axis=1),'fc2_colmean':B.mean(0)}
for name,f in features.items():
    print(name,'mean/std',f.mean(),f.std())
    print('corr B rows',np.array([np.corrcoef(f,r)[0,1] for r in B]))
print('group average fc2 weight distributions')
for name,idx in groups.items():
    m=B[idx].mean(0)
    print(name,'mean std quantiles',m.mean(),m.std(),np.quantile(m,[0,.1,.25,.5,.75,.9,1]))
    print('with A mean, b',np.corrcoef(m,A.mean(1))[0,1],np.corrcoef(m,a)[0,1])
print('fc1mean sorted bins: B row means and fc1b')
idx=np.argsort(A.mean(1))
for k in np.array_split(idx,8):
    print(len(k),'Amean',A[k].mean(),'a',a[k].mean(),'B',B[:,k].mean(1))
idx=np.argsort(B.mean(0))
print('B colmean bins')
for k in np.array_split(idx,8):
    print('Bmean',B[:,k].mean(),'Amean',A[k].mean(),'a',a[k].mean(),'rows',B[:,k].mean(1))
print('B row difference norms within groups')
for name in ['cats','dogs','unaffected']:
    ids=groups[name]
    C=B[ids]-B[ids].mean(0)
    print(name, 'contrast sv',np.linalg.svd(C,compute_uv=False), 'contrast gram\n',C@C.T)
print('centered B singular values',np.linalg.svd(B-B.mean(0),compute_uv=False))
# Weight-only row-wise affine regression of A against B's output directions.
Bc=B-B.mean(0)
coeff=np.linalg.lstsq(Bc.T,A,rcond=None)[0]
print('B to A coefficients rowmeans',coeff.mean(1))
print('coeff raw gram\n',coeff@coeff.T)
# Inspect common vectors without dumping all matrices.
print('A left centered singulars',np.linalg.svd(A-A.mean(1,keepdims=True),compute_uv=False)[:20])
print('B colmean values',B.mean(0))
print('A rowmeans',A.mean(1))

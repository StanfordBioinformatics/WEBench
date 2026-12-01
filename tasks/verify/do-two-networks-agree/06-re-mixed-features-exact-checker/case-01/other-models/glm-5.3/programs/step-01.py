# WHY: Inspect the supplied weights and look for structural relationships between A and B (differences, ranks, sparsity, integer/power-of-two structure) that suggest which case holds and what certificate is possible.
import numpy as np, os, json
W = globals().get('W')
if W is None:
    # tolerate alternate preloading conventions
    W = {k:v for k,v in globals().items() if k.startswith(('A_','B_'))}
print('keys', sorted(W.keys()))
for k in sorted(W.keys()):
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, 'min', a.min(), 'max', a.max(), 'nnz', np.count_nonzero(a), 'uniq', len(np.unique(a)))
print('\nDirect weight differences:')
for k in ['W1','b1','W2','b2','W3','b3','W4','b4']:
    A=np.asarray(W['A_'+k]); B=np.asarray(W['B_'+k])
    D=B-A
    print(k, 'diff nnz',np.count_nonzero(D),'norm',np.linalg.norm(D), 'unique count',len(np.unique(D)))
print('\nFirst-layer unit-wise comparison:')
A1=np.asarray(W['A_W1']); B1=np.asarray(W['B_W1']); ab1=np.asarray(W['A_b1']); bb1=np.asarray(W['B_b1'])
nA=np.count_nonzero(A1,axis=1); nB=np.count_nonzero(B1,axis=1)
print('nonzero input counts A',np.unique(nA,return_counts=True))
print('nonzero input counts B',np.unique(nB,return_counts=True))
# exact ratio tests row-wise
rows=[]
for i in range(A1.shape[0]):
    da=A1[i]; db=B1[i]
    r=[]
    for j in np.union1d(np.flatnonzero(da),np.flatnonzero(db)):
        if da[j]==0 or db[j]==0 or da[j]%db[j]!=0:
            r.append((j,da[j],db[j],None))
        else: r.append((j,da[j],db[j],da[j]/db[j]))
    if (ab1[i],bb1[i])!=(0,0):
        if bb1[i]!=0 and ab1[i]%bb1[i]==0: r.append(('b',ab1[i],bb1[i],ab1[i]/bb1[i]))
        else: r.append(('b',ab1[i],bb1[i],None))
    rows.append(r)
print('first 20 detailed row relations')
for i,r in enumerate(rows[:20]): print(i,r)
print('rows with relation count summary', np.bincount([len(r) for r in rows]))

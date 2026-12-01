# WHY: Find exact proportional affine forms and global box bounds; these are weight-only identities and bounding analysis.
import numpy as np, math, functools
from collections import Counter, defaultdict
A=np.column_stack([W['W1'], W['b1']])
scale=1
while not np.all(A*scale==np.rint(A*scale)): scale*=2
Ai=np.rint(A*scale).astype(np.int64)
groups=defaultdict(list); signed=defaultdict(list)
scales=[]; keys=[]
for i,row in enumerate(Ai):
    g=functools.reduce(math.gcd,map(int,abs(row)))
    key=tuple(row//g)
    keys.append(key); scales.append(g/scale); groups[key].append(i)
    s=1 if next(v for v in key if v)!=abs(next(v for v in key if v)) else 0
    sk=tuple(-v for v in key) if s else key
    signed[sk].append(i)
lb=W['b1']+np.minimum(W['W1']*W['lo'],W['W1']*W['hi']).sum(1)
ub=W['b1']+np.maximum(W['W1']*W['lo'],W['W1']*W['hi']).sum(1)
print('scale',scale,'positive ray groups',len(groups),'sizes',Counter(map(len,groups.values())))
print('unsigned groups',len(signed),'sizes',Counter(map(len,signed.values())))
print('globally inactive',np.flatnonzero(ub<=0).tolist())
print('globally active',np.flatnonzero(lb>=0).tolist())
print('bound ranges',lb.min(),lb.max(),ub.min(),ub.max())
print('first 8 unsigned group data')
for k,v in list(signed.items())[:8]: print(k,v, [scales[i] for i in v])
# Collapse positive proportional activations: h1_i = scales_i * relu(key_i . [x,1]).
G=list(groups)
C=np.column_stack([W['W2'][:,v]@np.array(scales)[v] for v in groups.values()])
print('collapsed W2',C.shape,'nnz',np.count_nonzero(C),'row nnz',Counter(np.count_nonzero(C,axis=1)))
print('C min max',C.min(),C.max())
import pickle
with open('/work/structure.pkl','wb') as f: pickle.dump(dict(keys=keys,scales=np.array(scales),groups=dict(groups),signed=dict(signed),G=G,C=C,lb=lb,ub=ub),f)

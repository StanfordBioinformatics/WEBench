# WHY: Algebraically reduce signed ReLU duplicates to an affine part plus a canonical hinge basis.
import numpy as np, pickle
from collections import Counter
with open('/work/structure.pkl','rb') as f: s=pickle.load(f)
K=np.array(list(s['signed']),dtype=float)
D=np.zeros((1536,len(K))); T=np.zeros((1536,13)); T[:,-1]=W['b2']
unit_group=np.empty(1536,dtype=int); unit_sign=np.empty(1536,dtype=int)
for g,(k,ids) in enumerate(s['signed'].items()):
    for i in ids:
        sign=1 if tuple(s['keys'][i])==k else -1
        c=W['W2'][:,i]*s['scales'][i]
        D[:,g]+=c
        if sign<0: T-=c[:,None]*K[g]
        unit_group[i]=g; unit_sign[i]=sign
print('D nnz',np.count_nonzero(D),'row nnz',Counter(np.count_nonzero(D,axis=1)))
print('D col nnz',Counter(np.count_nonzero(D,axis=0)))
print('affine T range',T.min(),T.max(),'row nnz',Counter(np.count_nonzero(T,axis=1)))
print('zero hinge rows',np.count_nonzero(np.all(D==0,axis=1)))
print('nonzero hinge groups',np.flatnonzero(np.any(D!=0,axis=0)).tolist())
for j in range(12):
    inds=np.flatnonzero(D[j])
    print('row',j,'T',T[j],'hinges',list(zip(inds.tolist(),D[j,inds].tolist()))[:15])
# Interval bounds on the simplified representation.
L=K[:,-1]+np.minimum(K[:,:12]*W['lo'],K[:,:12]*W['hi']).sum(1)
U=K[:,-1]+np.maximum(K[:,:12]*W['lo'],K[:,:12]*W['hi']).sum(1)
TL=T[:,-1]+np.minimum(T[:,:12]*W['lo'],T[:,:12]*W['hi']).sum(1)
TU=T[:,-1]+np.maximum(T[:,:12]*W['lo'],T[:,:12]*W['hi']).sum(1)
zlo=TL+np.maximum(D,0)@np.maximum(L,0)+np.minimum(D,0)@np.maximum(U,0)
zhi=TU+np.maximum(D,0)@np.maximum(U,0)+np.minimum(D,0)@np.maximum(L,0)
print('h2 inactive count',sum(zhi<=0),'active count',sum(zlo>=0),'uncertain',sum((zlo<0)&(zhi>0)))
print('interval limits percentiles',np.percentile(zlo,[0,10,50,90,100]),np.percentile(zhi,[0,10,50,90,100]))
s.update(K=K,D=D,T=T,unit_group=unit_group,unit_sign=unit_sign,zlo=zlo,zhi=zhi,L=L,U=U)
with open('/work/reduced.pkl','wb') as f: pickle.dump(s,f)

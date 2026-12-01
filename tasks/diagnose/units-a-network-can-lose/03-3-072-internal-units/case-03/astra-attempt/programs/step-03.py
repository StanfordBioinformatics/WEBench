# WHY: Canonicalize first-layer ridge functions algebraically and compute exact dyadic effective coefficients.
import numpy as np, json, math
from collections import defaultdict
D=np.load('/work/source_arrays.npz')
A,b,C,d,v,lo,hi=[D[k] for k in ['W1','b1','W2','b2','W3','lo','hi']]
E=np.c_[A,b]
for n in ['W1','b1','W2','b2','W3']:
    a=D[n]
    for p in range(30):
        if np.all(a*2**p==np.rint(a*2**p)): break
    print(n,'dyadic denominator exponent',p)
p=next(p for p in range(30) if np.all(E*2**p==np.rint(E*2**p)))
Ei=np.rint(E*2**p).astype(np.int64)
groups=defaultdict(list); Z=[]; scales=np.zeros(1536); gid=np.zeros(1536,dtype=int)
key_to_id={}
for i in range(1536):
    row=Ei[i]
    g=np.gcd.reduce(np.abs(row))
    g*=np.sign(row[np.flatnonzero(row)[0]])
    key=tuple(row//g)
    if key not in key_to_id:
        key_to_id[key]=len(Z); Z.append(np.array(key,dtype=float))
    k=key_to_id[key]; gid[i]=k; scales[i]=g/2**p; groups[k].append(i)
Z=np.array(Z)
# Choose convenient dyadic normalization.
norms=2.0**np.floor(np.log2(np.max(np.abs(Z),axis=1)))
Z/=norms[:,None]; scales*=norms[gid]
N=len(Z)
P=np.zeros((1536,N))
P[np.arange(1536),gid]=np.abs(scales)
R=np.minimum(scales,0)[:,None]*Z[gid]
Qn=C@P
Qa=C@R; Qa[:,-1]+=d
print('basis size',N,'nonlinear coefficient nnz',np.count_nonzero(Qn))
print('nonlinear row nnz counts',np.unique(np.count_nonzero(Qn,axis=1),return_counts=True))
print('affine row nnz counts',np.unique(np.count_nonzero(Qa,axis=1),return_counts=True))
print('nonlinear magnitude quantiles',np.quantile(np.abs(Qn),[0,.5,.9,.99,1]))
print('first 15 rows coefficient details')
for j in range(15):
    inds=np.flatnonzero(Qn[j])
    print(j,'affine',Qa[j].tolist(),'nonlinear',list(zip(inds[:15].tolist(),Qn[j,inds[:15]].tolist())), 'count',len(inds))
# Independent interval bounds after cancellation
ZL=np.maximum(Z[:,:12],0)@lo+np.minimum(Z[:,:12],0)@hi+Z[:,12]
ZU=np.maximum(Z[:,:12],0)@hi+np.minimum(Z[:,:12],0)@lo+Z[:,12]
qlo=np.maximum(Qa[:,:12],0)@lo+np.minimum(Qa[:,:12],0)@hi+Qa[:,12]+np.minimum(Qn,0)@np.maximum(ZU,0)+np.maximum(Qn,0)@np.maximum(ZL,0)
qhi=np.maximum(Qa[:,:12],0)@hi+np.minimum(Qa[:,:12],0)@lo+Qa[:,12]+np.maximum(Qn,0)@np.maximum(ZU,0)+np.minimum(Qn,0)@np.maximum(ZL,0)
print('second layer interval dead,active,uncertain',sum(qhi<=0),sum(qlo>=0),sum((qlo<0)&(qhi>0)))
print('qlo quantiles',np.quantile(qlo,[0,.1,.25,.5,.75,.9,1]))
print('qhi quantiles',np.quantile(qhi,[0,.1,.25,.5,.75,.9,1]))
np.savez('/work/canonical.npz',Z=Z,P=P,R=R,gid=gid,scales=scales,Qn=Qn,Qa=Qa,ZL=ZL,ZU=ZU,qlo=qlo,qhi=qhi)
json.dump([groups[k] for k in range(N)],open('/work/canonical_groups.json','w'))

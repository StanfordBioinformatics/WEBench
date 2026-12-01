# WHY: Identify exact affine proportionalities and global box bounds; these are symbolic weight analyses.
import numpy as np, math, collections
D=np.load('/work/weights.npz')
A=np.column_stack((D['W1'],D['b1']))
lo,hi=D['lo'],D['hi']
lb=D['b1']+np.minimum(D['W1']*lo,D['W1']*hi).sum(1)
ub=D['b1']+np.maximum(D['W1']*lo,D['W1']*hi).sum(1)
print('L1 bounds: dead',sum(ub<=0),'always active',sum(lb>=0),'crossing',sum((lb<0)&(ub>0)))
print('L1 range quantiles',np.quantile(lb,[0,.1,.5,.9,1]),np.quantile(ub,[0,.1,.5,.9,1]))
scale=2**20
assert np.all(A*scale==np.rint(A*scale))
keys=[]; factors=[]
groups=collections.defaultdict(list)
for i,a in enumerate(np.rint(A*scale).astype(np.int64)):
    g=math.gcd(*a.tolist())
    q=a//g if g else a
    key=tuple(q)
    keys.append(key); factors.append(g/scale)
    groups[key].append(i)
print('positive proportional groups',len(groups),'size histogram',collections.Counter(map(len,groups.values())))
signgroups=collections.defaultdict(list)
for key,ii in groups.items():
    sg=next((np.sign(v) for v in key if v),1)
    signgroups[tuple(int(sg*v) for v in key)].extend(ii)
print('signed proportional groups',len(signgroups),'sizes',collections.Counter(map(len,signgroups.values())))
print('dead indices',np.flatnonzero(ub<=0).tolist())
print('active indices',np.flatnonzero(lb>=0).tolist())
print('sample groups',list(groups.values())[:15])
G=list(groups.values())
rep=np.array([g[0] for g in G])
F=np.zeros((1536,len(G)))
for t,g in enumerate(G):
    for i in g:
        F[i,t]=factors[i]/factors[g[0]]
C=D['W2']@F
print('collapsed W2 shape',C.shape,'nonzero',np.count_nonzero(C),'density',np.mean(C!=0))
print('collapsed row nz hist',collections.Counter(np.count_nonzero(C,axis=1)))
print('collapsed column nz hist',collections.Counter(np.count_nonzero(C,axis=0)))
np.savez('/work/grouped.npz',F=F,C=C,rep=rep,lb=lb,ub=ub,factors=factors)

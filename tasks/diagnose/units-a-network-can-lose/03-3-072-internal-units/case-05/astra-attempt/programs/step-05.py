# WHY: Search algebraic cancellation identities in weights and symbolic coefficients, not behavior samples.
import numpy as np, collections, math
D=np.load('/work/weights.npz'); S=np.load('/work/symbolic.npz')
C,T,gi,ss=S['C'],S['T'],S['gi'],S['ss']
V=np.column_stack((C,T))
def propgroups(M,signed=False):
    res=collections.defaultdict(list)
    for i,row in enumerate(M):
        r=np.rint(row*2**20).astype(np.int64)
        assert np.array_equal(r.astype(float)/2**20,row)
        g=math.gcd(*r.tolist())
        if signed and g:
            g*=next(int(np.sign(z)) for z in r if z)
        res[tuple(r//g if g else r)].append(i)
    return [v for v in res.values() if len(v)>1]
for name,M in [('raw rows',np.column_stack((D['W2'],D['b2']))),('semantic rows',V),('W2 columns',D['W2'].T)]:
    for signed in [False,True]:
        groups=propgroups(M,signed)
        print(name,'signed',signed,'groups',groups)
q=np.count_nonzero(C>0,axis=1); r=np.count_nonzero(C<0,axis=1)
ix=np.unique(np.r_[np.argsort(q)[:20],np.argsort(r)[:20]])
print('extreme sign rows:')
for j in ix:
    print(j,'pos',q[j],'neg',r[j],'minmaxC',C[j].min(),C[j].max(),'T',T[j].tolist(),'W3',D['W3'][0,j])
cn=np.linalg.norm(D['W2'],axis=0)
rn=np.linalg.norm(D['W2'],axis=1)
print('col norms',list(zip(np.argsort(cn)[:30],np.sort(cn)[:30])))
print('row norms',list(zip(np.argsort(rn)[:30],np.sort(rn)[:30])))
pairs=[]
for g in range(len(S['Z'])):
    ix=np.flatnonzero(gi==g)
    for p,i in enumerate(ix):
        for k in ix[p+1:]:
            if ss[i]*ss[k]>0:
                delta=D['W2'][:,i]*abs(ss[i])+D['W2'][:,k]*abs(ss[k])
                pairs.append((np.count_nonzero(delta),int(i),int(k),np.max(abs(delta))))
print('same-activation pair residual sparsities',sorted(pairs)[:60])
np.save('/work/V.npy',V)

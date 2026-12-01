# WHY: Certify the last first-layer pair is non-silent and screen second-layer pairs by symbolic affine identities and LP positivity.
import numpy as np, json
from scipy.optimize import linprog
D=np.load('/work/source_arrays.npz');T=np.load('/work/canonical.npz');K=np.load('/work/deletion_candidates.npz')
Z=T['Z'];E=np.c_[D['W1'],D['b1']];C=D['W2'];v=D['W3'].ravel()
pair=np.array([387,686])
delta=C[:,387]+C[:,686]
assert np.array_equal(E[387],E[686])
assert np.flatnonzero(delta).tolist()==[1133] and delta[1133]==-1/16
pair_witness=[]
dead=np.array([684,1299,1444]);cancel=np.array([42,230])
unresolved=np.ones(1536,dtype=bool);unresolved[dead]=False;unresolved[cancel]=False
cert_region=np.full(1536,-1,dtype=int);maxima=np.full(1536,-np.inf)
for rid in K['regions']:
    R=np.load(f'/work/region{rid}.npz');H=R['H'];signs=R['signs']
    sg=1-2*signs.astype(int);AA=sg[:,None]*Z[:,:12];bb=-sg*Z[:,12]
    bounds=list(zip(D['lo'],D['hi']))
    active=(T['scales']>0)==signs[T['gid']]
    if active[387] and not pair_witness:
        res=linprog(-H[1133,:12],A_ub=AA,b_ub=bb,bounds=bounds,method='highs')
        val=H[1133,12]-res.fun if res.success else -np.inf
        print('pair counter-certificate region',rid,'affected preactivation maximum',val)
        if val>1e-7:pair_witness=[int(rid),float(val)]
    G=np.rint(H*8192).astype(np.int64)*np.rint(v*16).astype(np.int64)[:,None]
    mapping={}
    for j,row in enumerate(G):mapping.setdefault(row.tobytes(),[]).append(j)
    positive=0;skipped=0
    for j in np.flatnonzero(unresolved):
        matches=[k for k in mapping.get((-G[j]).tobytes(),[]) if k!=j and v[k]*v[j]<0]
        if matches:
            skipped+=1;continue
        res=linprog(-H[j,:12],A_ub=AA,b_ub=bb,bounds=bounds,method='highs')
        if res.success:
            val=H[j,12]-res.fun
            maxima[j]=max(maxima[j],val)
            if val>1e-7:
                unresolved[j]=False;cert_region[j]=rid;positive+=1
    print('region',rid,'new second-layer exclusions',positive,'symbolic collisions skipped',skipped,'unresolved',unresolved.sum())
print('last first pair non-silence certificate',pair_witness)
print('unresolved second rows',np.flatnonzero(unresolved).tolist())
np.savez('/work/second_candidates.npz',unresolved=unresolved,cert_region=cert_region,maxima=maxima,dead=dead,cancel=cancel)
json.dump({'first_pair_counter_certificate':pair_witness},open('/work/first_pair_result.json','w'))

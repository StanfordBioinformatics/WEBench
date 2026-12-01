# WHY: Verify positivity/non-cancellation witnesses exactly, certify the last first-layer pair is non-silent, and write the final 0/1 diagnosis.
import numpy as np, json
from scipy.optimize import linprog
D=np.load('/work/source_arrays.npz');T=np.load('/work/canonical.npz');K=np.load('/work/second_candidates.npz')
Fst=np.load('/work/deletion_candidates.npz')
assert not K['unresolved'].any()
assert not Fst['single'].any()
assert np.argwhere(np.triu(Fst['pair'],1)).tolist()==[[387,686]]
Z=T['Z'];N=len(Z);E=np.c_[D['W1'],D['b1']];v=D['W3'].ravel()
pz=next(p for p in range(30) if np.all(Z*2**p==np.rint(Z*2**p)))
Zi=np.rint(Z*2**pz).astype(np.int64)
Q=2**40
loi=np.rint(D['lo']*Q).astype(np.int64);hii=np.rint(D['hi']*Q).astype(np.int64)
assert np.max(np.sum(np.abs(Zi[:,:12]),axis=1))*max(np.max(np.abs(loi)),np.max(np.abs(hii)))+np.max(np.abs(Zi[:,12]))*Q < 2**62
cache={}
def get_region(rid):
    if rid not in cache:
        R=np.load(f'/work/region{rid}.npz');signs=R['signs'];H=R['H'];sg=1-2*signs.astype(int)
        active=(T['scales']>0)==signs[T['gid']]
        Hd=D['W2'][:,active]@E[active];Hd[:,12]+=D['b2']
        assert np.array_equal(H,Hd)
        Hi=np.rint(H*8192).astype(np.int64);assert np.array_equal(Hi/8192,H)
        G=Hi*np.rint(v*16).astype(np.int64)[:,None]
        mapping={}
        for j,row in enumerate(G):mapping.setdefault(row.tobytes(),[]).append(j)
        A=np.r_[np.c_[sg[:,None]*Z[:,:12],np.ones(N)],
                np.c_[np.r_[np.eye(12),-np.eye(12)],np.ones(24)]]
        b=np.r_[-sg*Z[:,12],D['hi'],-D['lo']]
        cache[rid]=(signs,sg,active,H,Hi,G,mapping,A,b)
    return cache[rid]
def verify_positive(j,rid,exclude_pair=True):
    signs,sg,active,H,Hi,G,mapping,A,b=get_region(rid)
    if exclude_pair:
        matches=[k for k in mapping.get((-G[j]).tobytes(),[]) if k!=j and v[k]*v[j]<0]
        assert not matches
    AA=np.r_[A,np.r_[-H[j,:12],1.][None,:]];bb=np.r_[b,H[j,12]]
    res=linprog(np.r_[np.zeros(12),-1.],A_ub=AA,b_ub=bb,
                bounds=[(None,None)]*12+[(0,.1)],method='highs')
    assert res.success and res.x[-1]>0,(j,rid,res.message)
    xi=np.rint(res.x[:12]*Q).astype(np.int64)
    # These are exact checks of the LP certificate's linear inequalities, not network evaluations.
    assert np.all(xi>loi) and np.all(xi<hii),(j,rid,'box')
    assert np.all(sg*(Zi[:,:12]@xi+Zi[:,12]*Q)<0),(j,rid,'cell')
    assert sum(int(Hi[j,k])*int(xi[k]) for k in range(12))+int(Hi[j,12])*Q>0,(j,rid,'positive halfspace')
    return res.x[-1],xi
margins=[];witnesses=np.zeros((1536,12),dtype=np.int64)
for j in np.flatnonzero(K['cert_region']>=0):
    margin,xi=verify_positive(int(j),int(K['cert_region'][j]))
    margins.append(margin);witnesses[j]=xi
assert len(margins)==1531
pair_margin,_=verify_positive(1133,2,exclude_pair=False)
assert get_region(2)[2][387] and get_region(2)[2][686]
print('Exact second-layer exclusion certificates',len(margins),'minimum LP margin',min(margins))
print('Exact last first-pair counter-certificate margin',pair_margin)
np.savez('/work/positivity_certificates.npz',witness_numerators=witnesses,denominator=np.array(Q),regions=K['cert_region'])
removable=np.zeros(3072,dtype=np.float64)
locations=np.array([1578,1766,2220,2835,2980])
removable[locations]=1.0
assert np.all(np.isin(removable,[0.,1.]))
np.savez('/work/answer.npz',removable=removable)
print('Removable hidden units',np.flatnonzero(removable).tolist())
print('Answer shape',removable.shape,'dtype',removable.dtype)

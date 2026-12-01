# WHY: Find complementary kink regions through global feasibility constraints, without requiring a difficult coverage optimum.
from pathlib import Path
import numpy as np, sys
p=Path('/work/region_cert.py')
text=p.read_text()
text=text.replace("time_limit=30,force=()):","time_limit=30,force=(),min_coverage=None):")
text=text.replace("res=milp(cost,integrality=", """if min_coverage is not None:
        coverage_const=np.count_nonzero(priority & (T['scales']<0))
        AA=sparse.vstack([AA,sparse.csr_matrix(cost[None,:])],format='csr')
        lower=np.r_[lower,-np.inf]
        upper=np.r_[upper,coverage_const-min_coverage]
        cost=np.zeros_like(cost)
    res=milp(cost,integrality=""")
p.write_text(text)
sys.path.insert(0,'/work')
from region_cert import make_region
from kink_cert import kink_screen
D=np.load('/work/source_arrays.npz');T=np.load('/work/canonical.npz')
K=np.load('/work/deletion_candidates.npz')
s=K['single'].copy();pairs=K['pair'].copy();covered=K['covered'].copy();regions=K['regions'].tolist()
E=np.rint(np.c_[D['W1'],D['b1']]*64).astype(np.int64)
C=np.rint(D['W2']*128).astype(np.int64)
for rid in [1,2,3]:
    target=rid
    R=make_region(D,T,target,s,time_limit=75,min_coverage=max(1,int(s.sum()*.52)))
    if R is None:break
    np.savez(f'/work/region{rid}.npz',**R)
    active=(T['scales']>0)==R['signs'][T['gid']]
    ss,pp,orig,exc=kink_screen(R['H'],active,target,E,C)
    assert orig.tolist()==[target]
    s&=ss;pairs&=pp;covered|=active;regions.append(rid)
    print('after region',rid,'remaining singles',s.sum(),'pairs',np.count_nonzero(np.triu(pairs,1)))
    if s.sum()<80:print('single candidates',np.flatnonzero(s).tolist())
    np.savez('/work/deletion_candidates.npz',single=s,pair=pairs,covered=covered,regions=np.array(regions))

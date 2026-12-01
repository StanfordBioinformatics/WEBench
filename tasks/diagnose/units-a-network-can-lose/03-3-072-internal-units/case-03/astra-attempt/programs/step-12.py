# WHY: Extend the activation-region/kink certificate coverage and intersect necessary conditions for silent deletions.
import numpy as np,sys
sys.path.insert(0,'/work')
from split_cert import split_region
from kink_cert import kink_screen
D=np.load('/work/source_arrays.npz');T=np.load('/work/canonical.npz');K=np.load('/work/deletion_candidates.npz')
s=K['single'].copy();pairs=K['pair'].copy();covered=K['covered'].copy();regions=K['regions'].tolist()
E=np.rint(np.c_[D['W1'],D['b1']]*64).astype(np.int64);C=np.rint(D['W2']*128).astype(np.int64)
for rid in range(4,11):
    if not s.any():break
    R=split_region(D,T,s,focus=int(np.flatnonzero(s)[0]))
    if R is None:continue
    np.savez(f'/work/region{rid}.npz',**R)
    active=(T['scales']>0)==R['signs'][T['gid']]
    ss,pp,orig,exc=kink_screen(R['H'],active,R['target'],E,C)
    assert orig.tolist()==[R['target']]
    s&=ss;pairs&=pp;covered|=active;regions.append(rid)
    print('after region',rid,'remaining singles',s.sum(),'pairs',np.count_nonzero(np.triu(pairs,1)))
    if s.sum()<40:print('single candidates',np.flatnonzero(s).tolist())
    np.savez('/work/deletion_candidates.npz',single=s,pair=pairs,covered=covered,regions=np.array(regions))
print('remaining pairs',np.argwhere(np.triu(pairs,1)).tolist() if pairs.sum()<150 else 'too many')

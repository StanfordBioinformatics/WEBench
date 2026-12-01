# WHY: Disprove silence of the last first-layer pair by exact symbolic output-difference coefficients on a feasible region.
import numpy as np, pickle, sys, itertools
from scipy.optimize import linprog
sys.path.insert(0,'/work')
import region_certify as rc
with open('/work/reduced.pkl','rb') as f: s=pickle.load(f)
with open('/work/completeness.pkl','rb') as f: state=pickle.load(f)
Ai,Vi,bi=rc.initialize(W,s)
pairs=np.argwhere(np.triu(state['pairs'],1))
print('last first-layer pairs',pairs.tolist())
assert pairs.tolist()==[[129,198]]
assert not state['singles'].any() and not state['remaining2']
found=None
for ci,cell in enumerate(state['cells']):
    active,AA,F=rc.coefficients(W,s,cell,Ai,Vi,bi)
    if not active[129]: continue
    shift=Vi[:,129,None]*AA[129]+Vi[:,198,None]*AA[198]
    affected=np.flatnonzero(np.any(shift!=0,axis=1))
    assert affected.tolist()==[6,619,649]
    G=F-shift
    forms=np.vstack([F[affected],G[affected]])
    nrm=2.**np.ceil(np.log2(np.maximum(np.max(abs(forms[:,:12]/8192),axis=1),1)))
    knrm=2.**np.ceil(np.log2(np.max(abs(s['K'][:,:12]),axis=1)))
    width=W['hi']-W['lo']
    for bits in itertools.product([-1,1],repeat=6):
        bits=np.array(bits)
        ext=np.vstack([
            np.column_stack([cell['M'],knrm]),
            np.column_stack([-bits[:,None]*forms[:,:12]/8192,nrm]),
            np.column_stack([np.eye(12),width]),
            np.column_stack([-np.eye(12),width])])
        rhs=np.r_[cell['v'],bits*forms[:,12]/8192,W['hi'],-W['lo']]
        r=linprog(np.r_[np.zeros(12),-1.],A_ub=ext,b_ub=rhs,
                  bounds=[(None,None)]*12+[(0,.5)],method='highs')
        if not r.success or r.x[-1]<=1e-9: continue
        wi=np.rint(W['W3'][0,affected]*16).astype(np.int64)
        difference=(wi[:,None]*F[affected]*(bits[:3]>0)[:,None]).sum(0)
        difference-=(wi[:,None]*G[affected]*(bits[3:]>0)[:,None]).sum(0)
        if np.any(difference):
            found=dict(cell=ci,affected=affected,bits=bits,margin=r.x[-1],
                       difference_numerator=difference,denominator=131072,
                       inequalities=ext,rhs=rhs,witness=r.x)
            break
    if found: break
assert found is not None
print('non-silence certificate: cell',found['cell'],'margin',found['margin'],
      'signs',found['bits'].tolist())
print('nonzero affine difference numerator',found['difference_numerator'].tolist(),
      'denominator',found['denominator'])
state['pairs'][129,198]=False; state['pairs'][198,129]=False
state['last_pair_certificate']=found
with open('/work/completeness.pkl','wb') as f: pickle.dump(state,f)

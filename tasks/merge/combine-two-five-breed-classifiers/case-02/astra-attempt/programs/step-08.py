# WHY: Optimize only a regularized weight-factorization objective; retain the lowest tensor-loss iterate.
from pathlib import Path
import numpy as np, json
base=Path('/work/geometric_merge.py').read_text()
needle="    nnext=np.einsum('oi...,ij->oj...',nxt,d[:,None]*P)"
insert=r'''
    # Alternating factorization of weight tensors, not outputs or activations.
    nw0=nw.copy(); nb0=nb.copy(); nv0=nv.copy()
    mass=P0.T@sal
    beta=0.25
    def objective(P,nv):
        return float((sal[:,None]*(v-P@nv)**2).sum()
                     +reg*(sal[:,None]*(P-P0)**2).sum()
                     +beta*(mass[:,None]*(nv-nv0)**2).sum())
    initial_obj=objective(P,nv)
    best=(initial_obj,nw.copy(),nb.copy(),nv.copy(),P.copy())
    hist=[initial_obj/sal.sum()]
    for outer in range(24):
        Hproto=P.T@(sal[:,None]*P)+beta*np.diag(mass)
        rhsw=P.T@(sal[:,None]*wn.reshape(len(w),-1))+beta*mass[:,None]*nw0.reshape(target,-1)
        rhsb=P.T@(sal*bn)+beta*mass*nb0
        nw=np.linalg.solve(Hproto,rhsw).reshape(nw.shape)
        nb=np.linalg.solve(Hproto,rhsb)
        nv=desc(nw,nb,power,G,mean_weight)
        scales=np.linalg.norm(nv,axis=1)
        nw/=scales[:,None,None,None]; nb/=scales; nv/=scales[:,None]
        gram=nv@nv.T
        H=gram+reg*np.eye(target); R=v@nv.T+reg*P0
        inv=np.linalg.inv(H)
        P=R@inv
        direction=inv@np.ones(target)
        P+=(1-P.sum(1))[:,None]*direction[None,:]/direction.sum()
        obj=objective(P,nv)
        hist.append(obj/sal.sum())
        if obj<best[0]:
            best=(obj,nw.copy(),nb.copy(),nv.copy(),P.copy())
    _,nw,nb,nv,P=best
    gram=nv@nv.T
    sv=np.linalg.svd(np.sqrt(sal)[:,None]*v,compute_uv=False)
    rank_floor=float((sv[target:]**2).sum()/sal.sum())
'''
assert needle in base
refined=base.replace(needle,insert+'\n'+needle)
refined=refined.replace("map_min=float(P.min()),map_max=float(P.max()))",
                       "map_min=float(P.min()),map_max=float(P.max()), rank_floor=rank_floor, objective_history=hist, selected_objective=best[0]/sal.sum())")
Path('/work/refined_merge.py').write_text(refined)
ns={}
exec(refined,ns)
spec={'power':[4,2,1],'mean':[0,.5,.5],'reg':.5,'mode':'affine'}
out,metas=ns['build'](spec)
np.savez('/work/refined_affine.npz',**out)
Path('/work/refined_affine_meta.json').write_text(json.dumps(dict(spec=spec,layers=metas)))
for l,m in zip(['c1','c2','c3'],metas):
    print(l,'weight error',round(m['weighted_error'],5),'rank floor',round(m['rank_floor'],5),
          'objective start/end',np.round([m['objective_history'][0],m['selected_objective']],5),
          'map range',np.round([m['map_min'],m['map_max']],3))

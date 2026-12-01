# WHY: Use globally optimized LP activation patterns to certify the seven narrowly active second-layer units.
import numpy as np, pickle, sys, time
from scipy.optimize import linprog
sys.path.insert(0,'/work')
import region_certify as rc
with open('/work/reduced.pkl','rb') as f: s=pickle.load(f)
with open('/work/completeness.pkl','rb') as f: state=pickle.load(f)
with open('/work/special_lp.pkl','rb') as f: opt=pickle.load(f)
Ai,Vi,bi=rc.initialize(W,s)
start=time.time()
for j in sorted(list(state['remaining2'])):
    data=opt[j]['bestdata']
    signs=np.where(data['solution'][12:]>1e-7,1,-1).astype(np.int8)
    pos=np.flatnonzero(s['D'][j]>0)
    for g,bit in zip(pos,data['mask']): signs[g]=1 if bit else -1
    K=s['K']; A=K[:,:12]; b=K[:,12]
    M=-signs[:,None]*A; v=signs*b
    norm=2.**np.ceil(np.log2(np.max(abs(A),axis=1)))
    width=W['hi']-W['lo']
    ext=np.vstack([np.column_stack([M,norm]),
                   np.column_stack([np.eye(12),width]),
                   np.column_stack([-np.eye(12),width])])
    ev=np.r_[v,W['hi'],-W['lo']]
    r=linprog(np.r_[np.zeros(12),-1.],A_ub=ext,b_ub=ev,
              bounds=[(None,None)]*12+[(0,.5)],method='highs')
    assert r.success and r.x[-1]>1e-10, (j,r.message,r.x)
    cell=dict(signs=signs,M=M,v=v,margin=r.x[-1],seed=None,force=('LP maximum',j))
    active,AA,F=rc.coefficients(W,s,cell,Ai,Vi,bi)
    eliminated,vals=rc.layer2_exclusions(W,cell,F,state['remaining2'])
    state['remaining2'].difference_update(eliminated)
    assert j in eliminated
    kink=rc.find_kink(W,cell,F,5000+j)
    result=None
    if kink:
        result=rc.kink_filter(W,AA,F,Vi,kink[0],state['pairs'],state['singles'])
    state['cells'].append(cell)
    state['evidence'].append(dict(eliminated=eliminated,maxima=vals,kink=kink,result=result))
    print('target row',j,'cell margin',cell['margin'],'certified max',vals[j],
          'L2 remaining',len(state['remaining2']),'kink',kink,'filter',result,
          'elapsed',round(time.time()-start,2),flush=True)
    with open('/work/completeness.pkl','wb') as f: pickle.dump(state,f)
print('remaining first singles',np.flatnonzero(state['singles']).tolist())

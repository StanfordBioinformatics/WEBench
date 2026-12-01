# WHY: Use full-box LP feasibility margins to test overlap between changed ReLUs and active concave gates.
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack
S=np.load('/work/symbolic.npz')
T=np.load('/work/exact_alignment.npz')
E=S['reps1']; R=S['reps2']; D=T['delta']
m=len(E)
base=csr_matrix(np.hstack([E[:,1:],-np.eye(m),np.zeros((m,1))]))
bbase=-E[:,0]
bounds=[(-1.,1.)]*16+[(0.,float(u)) for u in S['upper'][17:17+m]]+[(None,None)]
objective=np.zeros(16+m+1);objective[-1]=-1
rows=[];points=[]
print('Residual sign counts:',np.sum(D>0),np.sum(D<0))
for pair,(ka,kb) in enumerate(zip(T['a_groups'],T['b_groups'])):
    assert np.all(R[ka,17:17+m]<=0)
    assert np.all(D[pair]>=0)
    gate=np.r_[np.zeros(16),-R[ka,17:17+m],1.]
    for col in np.flatnonzero(D[pair]):
        assert 17<=col<17+m
        j=col-17
        term=np.r_[-E[j,1:],np.zeros(m),1.]
        aub=vstack([base,csr_matrix(gate[None,:]),csr_matrix(term[None,:])],format='csr')
        bub=np.r_[bbase,R[ka,0],E[j,0]]
        res=linprog(objective,A_ub=aub,b_ub=bub,bounds=bounds,method='highs')
        assert res.success,res.message
        margin=-res.fun
        rows.append([pair,ka,kb,j,D[pair,col],margin])
        points.append(res.x[:16])
rows=np.asarray(rows)
points=np.asarray(points)
positive=np.flatnonzero(rows[:,-1]>1e-8)
print('Overlap tests:',len(rows),'strictly positive margins:',len(positive))
print('Margin quantiles:',np.quantile(rows[:,-1],[0,.1,.5,.9,1]))
for i in positive[np.argsort(rows[positive,-1])[::-1]][:40]:
    print('row',int(i),'pair,Agroup,Bgroup,L1group,coefficient,margin',rows[i].tolist())
np.savez('/work/overlap_lp.npz',rows=rows,points=points)

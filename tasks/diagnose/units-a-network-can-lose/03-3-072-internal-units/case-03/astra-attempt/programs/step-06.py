# WHY: Compute exact global maxima of piecewise-concave special preactivations by exhaustive positive-term region LPs.
import numpy as np, itertools, json
from scipy.optimize import linprog
from scipy import sparse
D=np.load('/work/source_arrays.npz');T=np.load('/work/canonical.npz')
Z,Qn,Qa,ZL,ZU=[T[k] for k in ['Z','Qn','Qa','ZL','ZU']]
lo,hi=D['lo'],D['hi']; C=D['W2'];E=np.c_[D['W1'],D['b1']]
N=len(Z)
A0=sparse.hstack([sparse.csr_matrix(Z[:,:12]),-sparse.eye(N)],format='csr')
b0=-Z[:,12]
bounds=list(zip(lo,hi))+[(0,None)]*N
special=np.flatnonzero(np.sum(Qn>0,axis=1)<10)
results=[]
for j in special:
    pos=np.flatnonzero(Qn[j]>0)
    best=-np.inf;bst=None;values=[]
    for bits in itertools.product([0,1],repeat=len(pos)):
        qa=Qa[j].copy();qn=Qn[j].copy()
        if len(pos):
            qa+= (qn[pos]*np.array(bits))@Z[pos]
            qn[pos]=0
            signs=1-2*np.array(bits)
            Ab=sparse.hstack([sparse.csr_matrix(signs[:,None]*Z[pos,:12]),sparse.csr_matrix((len(pos),N))])
            bb=-signs*Z[pos,12]
            AA=sparse.vstack([A0,Ab],format='csr');bb=np.r_[b0,bb]
        else: AA=A0;bb=b0
        res=linprog(-np.r_[qa[:12],qn],A_ub=AA,b_ub=bb,bounds=bounds,method='highs')
        val=qa[12]-res.fun if res.success else -np.inf
        values.append(val)
        if val>best: best=val;bst=bits
    print('row',j,'positive terms',pos.tolist(),'max',best,'regions',len(values),'best region',bst)
    results.append(dict(row=int(j),maximum=float(best),positive=pos.tolist(),region=bst,region_maxima=values))
i,j=387,686
r=E[j,np.flatnonzero(E[i])[0]]/E[i,np.flatnonzero(E[i])[0]]
delta=C[:,i]+r*C[:,j]
print('first pair ratio',r,'residual rows',np.flatnonzero(delta).tolist(),'values',delta[delta!=0].tolist())
print('pair incoming row',E[i].tolist())
for k in np.flatnonzero(delta):
    print('residual row',k,'W3',D['W3'][0,k],'bias',D['b2'][k],'C entries',C[k,[i,j]].tolist())
json.dump(results,open('/work/special_maxima.json','w'))

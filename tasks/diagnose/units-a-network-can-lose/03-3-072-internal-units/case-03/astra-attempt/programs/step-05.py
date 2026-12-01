# WHY: Certify second-layer inactivity with global ReLU-envelope LP bounds and inspect residual algebraic pairs.
import numpy as np, json
from scipy.optimize import linprog
from scipy import sparse
D=np.load('/work/source_arrays.npz'); T=np.load('/work/canonical.npz')
Z,Qn,Qa,ZL,ZU=[T[k] for k in ['Z','Qn','Qa','ZL','ZU']]
lo,hi=D['lo'],D['hi']; C=D['W2']; v=D['W3'].ravel()
N=len(Z)
# Variables x and r_g. Constraints r>=z, r>=0, r<=U/(U-L)*(z-L).
slope=ZU/(ZU-ZL)
AA=sparse.vstack([
    sparse.hstack([sparse.csr_matrix(Z[:,:12]),-sparse.eye(N)]),
    sparse.hstack([-sparse.csr_matrix(slope[:,None]*Z[:,:12]),sparse.eye(N)])
],format='csr')
bb=np.r_[-Z[:,12],slope*(Z[:,12]-ZL)]
bounds=list(zip(lo,hi))+list(zip(np.zeros(N),np.maximum(ZU,0)))
special=np.flatnonzero(np.sum(Qn>0,axis=1)<10)
upper=np.full(1536,np.inf)
for j in special:
    c=-np.r_[Qa[j,:12],Qn[j]]
    res=linprog(c,A_ub=AA,b_ub=bb,bounds=bounds,method='highs')
    upper[j]=Qa[j,12]-res.fun if res.success else np.inf
    print('global LP upper',j,upper[j], 'status',res.status)
dead=np.flatnonzero(upper<=-1e-7)
print('certified dead candidates',dead.tolist())
# Check equal first functions whose joint deletion affects only provisionally dead or cancelling rows.
keep=np.ones(1536,dtype=bool);keep[dead]=False;keep[[42,230]]=False
E=np.c_[D['W1'],D['b1']]
pg=json.load(open('/work/groups.json'))['positive_groups']
p1=[];near=[]
for g in pg:
    for ii,i in enumerate(g):
        k=np.flatnonzero(E[i])[0]
        for j in g[ii+1:]:
            r=E[j,k]/E[i,k]
            delta=C[:,i]+r*C[:,j]
            support=np.flatnonzero(delta[keep])
            if len(support)==0:
                p1.append([i,j])
                print('first pair residual',i,j,'rows',np.flatnonzero(delta).tolist(),'delta',delta[delta!=0].tolist())
            if np.count_nonzero(delta)<30:
                near.append([i,j,int(np.count_nonzero(delta))])
print('first pair candidates',p1)
print('near column pairs',near)
# Search output-weighted effective row pairs with small differences.
F=Qn*v[:,None]; Fa=Qa*v[:,None]
M=np.c_[F,Fa]
norm=np.sum(M*M,axis=1)
ds=norm[:,None]+norm[None,:]+2*(M@M.T)
ds[v[:,None]*v[None,:]>=0]=np.inf
inds=np.unravel_index(np.argsort(ds,axis=None)[:60],ds.shape)
print('nearest opposite weighted effective rows')
for i,j in zip(*inds):
    if i<j:
        delta=M[i]+M[j]
        print(i,j,'norm',np.linalg.norm(delta),'nnz',np.count_nonzero(delta))
np.savez('/work/lp_stage.npz',upper=upper,dead=dead,first_candidates=np.array(p1,dtype=int).reshape(-1,2))

# WHY: Compute global preactivation maxima by exact activation-case decomposition and LP, with conservative dual bounds.
import numpy as np, itertools
from scipy.optimize import linprog
from scipy import sparse
D=np.load('/work/weights.npz'); S=np.load('/work/symbolic.npz')
Z,C,T=S['Z'],S['C'],S['T']
targets=np.flatnonzero(np.sum(C>0,axis=1)<20)
lo,hi=D['lo'],D['hi']
results=[]
for j in targets:
    pos=np.flatnonzero(C[j]>0); neg=np.flatnonzero(C[j]<0)
    n=len(neg)
    base=sparse.hstack((sparse.csr_matrix(Z[neg,:12]),-sparse.eye(n)),format='csr')
    baseb=-Z[neg,12]
    L=np.r_[lo,np.zeros(n)]; U=np.r_[hi,np.maximum(S['zu'][neg],0)]
    best=-np.inf; certbest=-np.inf; nc=0
    for bits in itertools.product([0,1],repeat=len(pos)):
        bits=np.array(bits)
        aff=T[j].copy()
        if np.any(bits):
            active=pos[bits==1]
            aff+=C[j,active]@Z[active]
        signs=1-2*bits
        branch=sparse.hstack((sparse.csr_matrix(Z[pos,:12]*signs[:,None]),sparse.csr_matrix((len(pos),n))),format='csr')
        mat=sparse.vstack((base,branch),format='csr')
        rhs=np.r_[baseb,-Z[pos,12]*signs]
        obj=np.r_[-aff[:12],-C[j,neg]]
        res=linprog(obj,A_ub=mat,b_ub=rhs,bounds=list(zip(L,U)),method='highs')
        if res.status==2:
            continue
        assert res.success,(j,bits,res.message)
        val=aff[12]-res.fun
        best=max(best,val); nc+=1
        # Any nonnegative inequality multipliers give a rigorous box-residual bound.
        lam=np.maximum(-res.ineqlin.marginals,0).astype(np.longdouble)
        cm=(-obj).astype(np.longdouble)
        residual=cm-np.asarray(mat.T.astype(np.longdouble)@lam).ravel()
        upper=np.longdouble(aff[12])+lam@rhs.astype(np.longdouble)+np.sum(np.maximum(residual*L,residual*U),dtype=np.longdouble)
        certbest=max(certbest,float(upper)+1e-8)
    print('row',int(j),'positive hinges',pos.tolist(),'feasible branches',nc,'max',best,'conservative upper',certbest)
    results.append((j,best,certbest))
print('second pair weights',D['W3'][0,[145,364]])
ratio=D['W2'][364,0]/D['W2'][145,0]
print('second pair ratio',ratio,'weighted cancellation',D['W3'][0,145]+ratio*D['W3'][0,364])
for i,k in [(347,890)]:
    delta=D['W2'][:,i]*abs(S['ss'][i])+D['W2'][:,k]*abs(S['ss'][k])
    nz=np.flatnonzero(delta)
    print('first pair residual',i,k,'rows',nz,'coefficients',delta[nz],'incoming scales',S['ss'][[i,k]])
np.save('/work/special_max.npy',np.array(results))

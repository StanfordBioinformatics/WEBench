# WHY: Globally maximize the low-positive-hinge preactivations by exact ReLU branch decomposition.
import numpy as np, itertools
from scipy.optimize import linprog
D=np.load('/work/source_weights.npz'); K=np.load('/work/canonical.npz')
T=K['T']; C=K['C']; E=K['E']; lo=D['lo']; hi=D['hi']
targets=np.flatnonzero(np.sum(C>0,axis=1)<15)
results=[]
for j in targets:
    pos=np.flatnonzero(C[j]>0); neg=np.flatnonzero(C[j]<0)
    A=np.c_[T[neg,:12],-np.eye(len(neg))]
    rhs=-T[neg,-1]
    best=-np.inf; bestmask=None
    for bits in itertools.product([0,1], repeat=len(pos)):
        use=pos[np.array(bits,dtype=bool)]
        affine=E[j]+C[j,use]@T[use]
        obj=np.r_[affine[:12],C[j,neg]]
        res=linprog(-obj,A_ub=A,b_ub=rhs,
                    bounds=list(zip(lo,hi))+[(0,None)]*len(neg),method='highs')
        assert res.success
        val=-res.fun+affine[-1]
        if val>best: best=val; bestmask=bits
    results.append((int(j),float(best),len(pos)))
    print('second local index, global maximum, positive hinges:',results[-1])
np.savez('/work/special_max.npz',indices=np.array([r[0] for r in results]),maxima=np.array([r[1] for r in results]))

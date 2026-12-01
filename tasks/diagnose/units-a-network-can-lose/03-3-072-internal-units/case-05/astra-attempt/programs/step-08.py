# WHY: Prepare solver-certified activation witnesses and independent inputs for EXECUTE; do not evaluate any network.
import numpy as np, itertools
from scipy.optimize import linprog
from scipy import sparse
D=np.load('/work/weights.npz'); S=np.load('/work/symbolic.npz')
Z,C,T=S['Z'],S['C'],S['T']
rows=np.load('/work/special_max.npy')
live=rows[rows[:,1]>0,0].astype(int)
points=[]; labels=[]
for j in live:
    pos=np.flatnonzero(C[j]>0); neg=np.flatnonzero(C[j]<0); n=len(neg)
    base=sparse.hstack((sparse.csr_matrix(Z[neg,:12]),-sparse.eye(n)),format='csr')
    best=-np.inf; bestx=None
    for bits in itertools.product([0,1],repeat=len(pos)):
        bits=np.array(bits); aff=T[j].copy()
        active=pos[bits==1]
        if len(active): aff+=C[j,active]@Z[active]
        signs=1-2*bits
        branch=sparse.hstack((sparse.csr_matrix(Z[pos,:12]*signs[:,None]),sparse.csr_matrix((len(pos),n))),format='csr')
        mat=sparse.vstack((base,branch),format='csr')
        rhs=np.r_[-Z[neg,12],-Z[pos,12]*signs]
        res=linprog(np.r_[-aff[:12],-C[j,neg]],A_ub=mat,b_ub=rhs,
                    bounds=list(zip(D['lo'],D['hi']))+[(0,float(max(S['zu'][g],0))) for g in neg],method='highs')
        if res.success and aff[12]-res.fun>best:
            best=aff[12]-res.fun; bestx=res.x[:12].copy()
    points.append(np.clip(bestx,D['lo'],D['hi'])); labels.append(int(j))
rng=np.random.default_rng(93047)
points.extend(D['lo']+(D['hi']-D['lo'])*rng.random((10,12)))
X=np.array(points)
np.save('/work/crosscheck_inputs.npy',X)
np.save('/work/live_witness_rows.npy',live)
print('prepared',X.shape,'first six are LP witnesses for rows',labels)
candidate=np.zeros(3072)
candidate[1536+np.array([114,145,206,364,951,1288])]=1
np.savez('/work/candidate.npz',removable=candidate)
print('candidate removable global indices',np.flatnonzero(candidate).tolist())

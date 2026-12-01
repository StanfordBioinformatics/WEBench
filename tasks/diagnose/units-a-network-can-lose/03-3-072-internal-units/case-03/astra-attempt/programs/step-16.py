# WHY: Turn numerical LP results into exact rational certificates and verify all symbolic region transformations.
import numpy as np, json
from fractions import Fraction as F
from scipy.optimize import linprog
from scipy import sparse
D=np.load('/work/source_arrays.npz');T=np.load('/work/canonical.npz')
Z=T['Z'];N=len(Z);lo=D['lo'];hi=D['hi'];E=np.c_[D['W1'],D['b1']]
regions=np.load('/work/deletion_candidates.npz')['regions']
proof={}
# Exact certificates for the two branches of each globally inactive row.
for j in [684,1299,1444]:
    pos=np.flatnonzero(T['Qn'][j]>0);assert len(pos)==1
    uppers=[]
    for bit in [0,1]:
        qa=T['Qa'][j]+bit*T['Qn'][j,pos[0]]*Z[pos[0]]
        qn=T['Qn'][j].copy();qn[pos]=0
        sg=1-2*bit
        AA=sparse.vstack([
            sparse.hstack([sparse.csr_matrix(Z[:,:12]),-sparse.eye(N)]),
            sparse.hstack([sparse.csr_matrix((sg*Z[pos,:12]).reshape(1,12)),sparse.csr_matrix((1,N))])
        ],format='csr')
        bb=np.r_[-Z[:,12],-sg*Z[pos,12]]
        bounds=list(zip(lo,hi))+list(zip(np.zeros(N),T['ZU']))
        res=linprog(-np.r_[qa[:12],qn],A_ub=AA,b_ub=bb,bounds=bounds,method='highs')
        assert res.success
        # Any nonnegative multiplier is valid; quantization avoids relying on floating-point dual feasibility.
        lam=[F(int(max(0,round(-m*2**30))),2**30) for m in res.ineqlin.marginals]
        upper=F(float(qa[12]))+sum(F(float(bb[g]))*lam[g] for g in range(N+1))
        for k in range(12):
            residual=F(float(qa[k]))-sum(lam[g]*F(float(Z[g,k])) for g in range(N))-lam[-1]*F(float(sg*Z[pos[0],k]))
            upper+=residual*F(float(hi[k] if residual>=0 else lo[k]))
        for g in range(N):
            residual=F(float(qn[g]))+lam[g]
            if residual>0:upper+=residual*F(float(T['ZU'][g]))
        assert upper<0
        uppers.append(str(upper))
        print('exact certified upper',j,'branch',bit,float(upper))
    proof[str(j)]=uppers
# Verify all canonical-to-original affine transformations and exact kink witnesses.
kink_margins=[]
for rid in regions:
    R=np.load(f'/work/region{rid}.npz');signs=R['signs'];H=R['H'];target=int(R['target'])
    active=(T['scales']>0)==signs[T['gid']]
    Hdirect=D['W2'][:,active]@E[active];Hdirect[:,12]+=D['b2']
    assert np.array_equal(H,Hdirect)
    sg=1-2*signs.astype(int)
    A=np.r_[np.c_[sg[:,None]*Z[:,:12],np.ones(N)],
            np.c_[np.r_[np.eye(12),-np.eye(12)],np.ones(24)]]
    b=np.r_[-sg*Z[:,12],hi,-lo]
    res=linprog(np.r_[np.zeros(12),-1.],A_ub=A,b_ub=b,
                A_eq=np.r_[H[target,:12],0][None,:],b_eq=[-H[target,12]],
                bounds=[(None,None)]*12+[(0,.1)],method='highs')
    assert res.success and res.x[-1]>0
    x=[F(int(round(a*2**40)),2**40) for a in res.x[:12]]
    pivot=int(np.argmax(np.abs(H[target,:12])))
    x[pivot]=(-F(float(H[target,12]))-sum(F(float(H[target,k]))*x[k] for k in range(12) if k!=pivot))/F(float(H[target,pivot]))
    residuals=[F(float(b[r]))-sum(F(float(A[r,k]))*x[k] for k in range(12)) for r in range(len(b))]
    assert min(residuals)>0
    assert sum(F(float(H[target,k]))*x[k] for k in range(12))+F(float(H[target,12]))==0
    kink_margins.append(float(min(residuals)))
print('exact strict kink margins',kink_margins)
# Exact output pair cancellation in the stored weights.
v=D['W3'].ravel()
assert v[42]*v[230]<0
assert np.all(v[42]*D['W2'][42]+v[230]*D['W2'][230]==0)
assert v[42]*D['b2'][42]+v[230]*D['b2'][230]==0
print('cancelling pair weights',v[[42,230]].tolist(),'positive preactivation ratio',-v[42]/v[230])
json.dump({'dead_upper_bounds':proof,'exact_kink_margins':kink_margins},open('/work/exact_certificates.json','w'))

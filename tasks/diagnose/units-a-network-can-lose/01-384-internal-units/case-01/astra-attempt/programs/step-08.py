# WHY: Construct a full-dimensional activation region by LP domain splitting, then analyze affine coefficients and kink crossings.
import numpy as np
from scipy.optimize import linprog
D=np.load('/work/source_weights.npz'); K=np.load('/work/canonical.npz')
T=K['T']; m=len(T); lo=D['lo']; hi=D['hi']
rng=np.random.default_rng(7123)
order=rng.permutation(m); preferred=rng.choice([-1,1],m)
rows=[]; rhs=[]; signs=np.zeros(m,dtype=int)
# Positive margin certifies an interior activation region, not a point evaluation.
base=np.vstack([np.c_[np.eye(12),1/(hi-lo)],np.c_[-np.eye(12),1/(hi-lo)]])
baserhs=np.r_[hi,-lo]
scale=np.maximum(np.sum(abs(T[:,:12]),axis=1),1)
for g in order:
    for s in [preferred[g],-preferred[g]]:
        row=np.r_[-s*T[g,:12],scale[g]]
        res=linprog(np.r_[np.zeros(12),-1], A_ub=np.vstack([base]+rows+[row[None,:]]),
                    b_ub=np.r_[baserhs,rhs,s*T[g,-1]],
                    bounds=[(None,None)]*12+[(0,None)], method='highs')
        if res.success and res.x[-1]>1e-9:
            signs[g]=s; rows.append(row[None,:]); rhs.append(s*T[g,-1]); break
    assert signs[g]!=0
P=-signs[:,None]*T[:,:12]; pb=signs*T[:,-1]
active=(signs[K['gid']]*K['scales']>0)
F=np.c_[D['W1'],D['b1']]
R=D['W2'][:,active]@F[active]; R[:,-1]+=D['b2']
L=[]; U=[]
for j in range(192):
    rl=linprog(R[j,:12],A_ub=P,b_ub=pb,bounds=list(zip(lo,hi)),method='highs')
    ru=linprog(-R[j,:12],A_ub=P,b_ub=pb,bounds=list(zip(lo,hi)),method='highs')
    assert rl.success and ru.success
    L.append(rl.fun+R[j,-1]); U.append(-ru.fun+R[j,-1])
L=np.array(L); U=np.array(U)
cross=np.flatnonzero((L< -1e-7)&(U>1e-7))
print('region interior margin',res.x[-1])
print('active first count',np.sum(active))
print('live second count',np.sum(U>1e-7))
print('crossing second planes',cross.tolist())
print('largest crossing widths',sorted([(int(j),float(min(-L[j],U[j]))) for j in cross],key=lambda p:-p[1])[:10])
np.savez('/work/region0.npz',signs=signs,active=active,R=R,L=L,U=U,P=P,pb=pb)

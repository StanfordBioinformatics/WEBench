# WHY: Construct a full first-layer activation region by LP halfspace splits, and find second-layer kink hyperplanes crossing it.
import numpy as np
from scipy.optimize import linprog
from pathlib import Path
D=np.load('/work/weights.npz'); S=np.load('/work/symbolic.npz')
Z=S['Z']; m=len(Z)
rng=np.random.default_rng(12037)
order=rng.permutation(m)
sign=np.zeros(m,dtype=int)
# Positive-margin LPs establish open feasible regions, rather than evaluating chosen inputs.
AA=[]; bb=[]
for k in range(12):
    a=np.zeros(13); a[k]=1; a[-1]=1
    AA.append(a); bb.append(D['hi'][k])
    a=np.zeros(13); a[k]=-1; a[-1]=1
    AA.append(a); bb.append(-D['lo'][k])
AA=np.array(AA); bb=np.array(bb)
objective=np.r_[np.zeros(12),-1.]
flips=0; margin=None
for g in order:
    sg=int(rng.choice([-1,1]))
    scale=max(1.,float(np.max(abs(Z[g,:12]))))
    row=np.r_[-sg*Z[g,:12],scale]
    rhs=sg*Z[g,12]
    mat=np.vstack((AA,row)); b=np.r_[bb,rhs]
    res=linprog(objective,A_ub=mat,b_ub=b,bounds=[(None,None)]*12+[(0,None)],method='highs')
    if not res.success or -res.fun<1e-7:
        sg=-sg; row=np.r_[-sg*Z[g,:12],scale]; rhs=sg*Z[g,12]
        mat=np.vstack((AA,row)); b=np.r_[bb,rhs]
        res=linprog(objective,A_ub=mat,b_ub=b,bounds=[(None,None)]*12+[(0,None)],method='highs')
        flips+=1
    assert res.success and -res.fun>1e-8,(g,res.message)
    AA=mat; bb=b; sign[g]=sg; margin=-res.fun
active=sign[S['gi']]*np.sign(S['ss'])>0
A=np.column_stack((D['W1'],D['b1']))
Q=(D['W2']*active[None,:])@A
Q[:,-1]+=D['b2']
R=-sign[:,None]*Z[:,:12]; r=sign*Z[:,12]
cross=[]
for j in rng.permutation(1536):
    if j in [145,364]: continue
    low=linprog(Q[j,:12],A_ub=R,b_ub=r,bounds=list(zip(D['lo'],D['hi'])),method='highs')
    high=linprog(-Q[j,:12],A_ub=R,b_ub=r,bounds=list(zip(D['lo'],D['hi'])),method='highs')
    assert low.success and high.success
    lower=low.fun+Q[j,12]; upper=-high.fun+Q[j,12]
    if lower<-.01 and upper>.01:
        cross.append((int(j),lower,upper))
        if len(cross)>=4: break
print('cell margin',margin,'flipped branches',flips,'active first units',sum(active))
print('crossing second-layer rows',cross)
np.savez('/work/cell_0.npz',sign=sign,active=active,Q=Q,cross=np.array(cross),margin=margin)
rng=np.random.default_rng(20937)
X=D['lo']+(D['hi']-D['lo'])*rng.random((16,12))
np.save('/work/crosscheck_inputs2.npy',X)

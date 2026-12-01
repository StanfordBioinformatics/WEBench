# WHY: Complete kink-based exclusions and test the lone near-cancelling pair through LP-certified region bounds.
import numpy as np, time, sys
from scipy.optimize import linprog
sys.path.insert(0,'/work')
from region_proof import make_cell,kink_mask
D=np.load('/work/weights.npz'); S=np.load('/work/symbolic.npz')
mask=np.load('/work/first_pair_mask.npy'); covered=np.load('/work/covered_active.npy')
for ci in range(10,17):
    start=time.time()
    remaining=np.flatnonzero(~covered)
    if not len(remaining): break
    target=int(remaining[0])
    cell=make_cell(87000+ci,target=target,maxcross=2)
    np.savez(f'/work/cell_{ci}.npz',**cell)
    print('cell',ci,'margin',cell['margin'],'target',target,'crossing',cell['cross'][:,0].astype(int).tolist(),flush=True)
    for j in cell['cross'][:,0].astype(int): mask &= kink_mask(cell,j)
    if len(cell['cross']): covered |= cell['active']
    extra=np.count_nonzero(np.triu(mask & (covered[:,None]|covered[None,:]),1))
    print('seconds',time.time()-start,'uncovered',np.flatnonzero(~covered).tolist(),
          'remaining pairs',np.count_nonzero(np.triu(mask,1)),'extra pairs',extra,'singles',sum(np.diag(mask)),flush=True)
    np.save('/work/first_pair_mask.npy',mask); np.save('/work/covered_active.npy',covered)

# Bound the only special first-layer pair on existing full activation regions.
A=np.column_stack((D['W1'],D['b1']))
for ci in range(17):
    try: cell=np.load(f'/work/cell_{ci}.npz')
    except FileNotFoundError: continue
    if not cell['active'][347]: continue
    Z=S['Z']; sign=cell['sign']; Q=cell['Q']
    mat=-sign[:,None]*Z[:,:12]; rhs=sign*Z[:,12]
    change=D['W2'][:,347,None]*A[347]+D['W2'][:,890,None]*A[890]
    affected=np.flatnonzero(np.any(change!=0,axis=1))
    statuses=[]; bounds=[]
    for j in affected:
        for form in [Q[j],Q[j]-change[j]]:
            l=linprog(form[:12],A_ub=mat,b_ub=rhs,bounds=list(zip(D['lo'],D['hi'])),method='highs')
            u=linprog(-form[:12],A_ub=mat,b_ub=rhs,bounds=list(zip(D['lo'],D['hi'])),method='highs')
            assert l.success and u.success
            lower=l.fun+form[12]; upper=-u.fun+form[12]
            bounds.append((int(j),lower,upper))
            statuses.append(1 if lower>1e-5 else 0 if upper < -1e-5 else -1)
    if all(st!=-1 for st in statuses):
        diff=np.zeros(13)
        for p,j in enumerate(affected):
            diff+=D['W3'][0,j]*(statuses[2*p]*Q[j]-statuses[2*p+1]*(Q[j]-change[j]))
        print('near-pair region',ci,'affected pre/post bounds',bounds,'output-difference affine coefficients',diff.tolist())
        if np.any(diff!=0):
            mask[347,890]=mask[890,347]=False
            print('pair (347,890) rigorously excluded by nonzero affine difference')
            np.save('/work/first_pair_mask.npy',mask)
            break
print('final surviving first pairs',np.count_nonzero(np.triu(mask,1)),'single/mixed candidates',sum(np.diag(mask)))

# WHY: Build targeted activation-region certificates using linear constraints, not chosen-point network evaluations.
import sys, itertools
sys.path.insert(0,'/work')
from region_analysis import *
state=dict(np.load('/work/candidates.npz'))
def constrained_region(seed, target_first=None, target_second=None):
    rng=np.random.default_rng(seed)
    C=K['C']; E=K['E']
    neg=np.array([],dtype=int); affine=None; bestmask=None
    if target_second is not None:
        j=target_second; pos=np.flatnonzero(C[j]>0); neg=np.flatnonzero(C[j]<0)
        best=-np.inf
        for bits in itertools.product([0,1],repeat=len(pos)):
            use=pos[np.array(bits,dtype=bool)]
            aff=E[j]+C[j,use]@T[use]
            rr=linprog(-np.r_[aff[:12],C[j,neg]],A_ub=np.c_[T[neg,:12],-np.eye(len(neg))],
                       b_ub=-T[neg,-1],bounds=list(zip(lo,hi))+[(0,None)]*len(neg),method='highs')
            val=-rr.fun+aff[-1]
            if val>best: best=val; affine=aff; bestmask=bits
        assert best>1
    nz=len(neg); nvar=13+nz
    # Variable order: x, negative-hinge epigraph variables, interior-margin delta.
    base=np.vstack([
        np.c_[np.eye(12),np.zeros((12,nz)),1/(hi-lo)],
        np.c_[-np.eye(12),np.zeros((12,nz)),1/(hi-lo)]])
    baserhs=np.r_[hi,-lo]
    if target_second is not None:
        base=np.vstack([base,np.c_[T[neg,:12],-np.eye(nz),np.zeros(nz)],
                        np.r_[-affine[:12],-K['C'][target_second,neg],0][None,:]])
        baserhs=np.r_[baserhs,-T[neg,-1],affine[-1]-0.5]
    order=list(rng.permutation(m)); preferred=rng.choice([-1,1],m)
    if target_first is not None:
        g=int(K['gid'][target_first]); order.remove(g); order=[g]+order
        preferred[g]=int(np.sign(K['scales'][target_first]))
    rows=[]; rhs=[]; signs=np.zeros(m,int)
    scale=np.maximum(np.sum(abs(T[:,:12]),axis=1),1)
    for g in order:
        choices=[preferred[g],-preferred[g]]
        if target_first is not None and g==K['gid'][target_first]: choices=choices[:1]
        for s in choices:
            row=np.r_[-s*T[g,:12],np.zeros(nz),scale[g]]
            rr=linprog(np.r_[np.zeros(nvar-1),-1],
                       A_ub=np.vstack([base]+rows+[row[None,:]]),
                       b_ub=np.r_[baserhs,rhs,s*T[g,-1]],
                       bounds=[(None,None)]*12+[(0,None)]*(nz+1),method='highs')
            if rr.success and rr.x[-1]>1e-9:
                signs[g]=s; rows.append(row[None,:]); rhs.append(s*T[g,-1]); break
        assert signs[g]!=0
    return finish_region(signs,float(rr.x[-1]))
H=constrained_region(9123,target_first=115)
np.savez('/work/region13.npz',**H)
print('region 13, first target 115',analyze_region(H,state),counts(state))
for n,j in enumerate([14,60,150,151,189],14):
    H=constrained_region(9123+n,target_second=j)
    np.savez('/work/region%d.npz'%n,**H)
    print('region',n,'second target',j,'upper',H['U'][j],'margin',H['margin'],
          'kinks',analyze_region(H,state),'remaining',counts(state))
np.savez('/work/candidates.npz',**state)
print('remaining singleton first',np.flatnonzero(state['s1']).tolist())
print('remaining first-first',list(zip(*np.nonzero(state['p11']))))
print('remaining singleton second',np.flatnonzero(state['s2']).tolist())
print('remaining mixed',list(zip(*np.nonzero(state['p12']))))
print('remaining second-second',list(zip(*np.nonzero(state['p22']))))

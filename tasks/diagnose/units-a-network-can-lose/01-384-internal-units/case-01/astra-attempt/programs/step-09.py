# WHY: Eliminate impossible silent sets by exact affine identities and certified kink crossings, without point evaluations.
code = r'''
import numpy as np
from scipy.optimize import linprog
D=np.load('/work/source_weights.npz'); K=np.load('/work/canonical.npz')
F=np.c_[D['W1'],D['b1']]; V=D['W2']; q=D['W3'][0]
T=K['T']; m=len(T); lo=D['lo']; hi=D['hi']
def initial():
    return dict(s1=np.ones(192,bool),s2=np.ones(192,bool),
                p11=np.triu(np.ones((192,192),bool),1),
                p12=np.ones((192,192),bool),
                p22=np.triu(np.ones((192,192),bool),1))
def sameplanes(rows,r):
    p=np.argmax(abs(r))
    return np.all(rows*r[p]==rows[:,p,None]*r[None,:],axis=1)&np.any(rows!=0,axis=1)
def analyze_region(H,state):
    active=H['active']; R=H['R']; L=H['L']; U=H['U']
    live=U>1e-7
    state['s2'][live]=False
    qr=q[:,None]*R
    possible=(~live[:,None]&~live[None,:]) | (
        (q[:,None]*q[None,:]<0)&np.all(qr[:,None,:]+qr[None,:,:]==0,axis=2))
    state['p22'] &= possible
    state['p12'][np.ix_(~active,live)]=False
    crossing=np.flatnonzero((L< -1e-7)&(U>1e-7))
    crossing=sorted(crossing,key=lambda j:-min(-L[j],U[j]))
    targets=[int(j) for j in crossing if np.count_nonzero(sameplanes(R,R[j]))==1]
    failed=np.zeros(192,bool)
    for i in np.flatnonzero(active):
        Rp=R-V[:,i,None]*F[i]
        for j in targets:
            matches=np.flatnonzero(sameplanes(Rp,R[j]))
            if len(matches)==0:
                failed[i]=True
                state['s1'][i]=False
                state['p12'][i,:]=False
                break
            if len(matches)==1:
                state['p12'][i,matches[0]]=False
    # A second, inactive first-layer removal makes no further change on this region.
    for i,k in zip(*np.nonzero(state['p11'])):
        if not active[i] and not active[k]: continue
        if (not active[i] and failed[k]) or (not active[k] and failed[i]):
            state['p11'][i,k]=False; continue
        Rp=R.copy()
        if active[i]: Rp-=V[:,i,None]*F[i]
        if active[k]: Rp-=V[:,k,None]*F[k]
        for j in targets:
            if not np.any(sameplanes(Rp,R[j])):
                state['p11'][i,k]=False; break
    return targets
def make_region(seed):
    rng=np.random.default_rng(seed)
    order=rng.permutation(m); preferred=rng.choice([-1,1],m)
    rows=[]; rhs=[]; signs=np.zeros(m,dtype=int)
    base=np.vstack([np.c_[np.eye(12),1/(hi-lo)],np.c_[-np.eye(12),1/(hi-lo)]])
    baserhs=np.r_[hi,-lo]
    scale=np.maximum(np.sum(abs(T[:,:12]),axis=1),1)
    for g in order:
        for s in [preferred[g],-preferred[g]]:
            row=np.r_[-s*T[g,:12],scale[g]]
            res=linprog(np.r_[np.zeros(12),-1],A_ub=np.vstack([base]+rows+[row[None,:]]),
                        b_ub=np.r_[baserhs,rhs,s*T[g,-1]],
                        bounds=[(None,None)]*12+[(0,None)],method='highs')
            if res.success and res.x[-1]>1e-9:
                signs[g]=s; rows.append(row[None,:]); rhs.append(s*T[g,-1]); break
        assert signs[g]!=0
    return finish_region(signs,float(res.x[-1]))
def finish_region(signs,margin=0):
    P=-signs[:,None]*T[:,:12]; pb=signs*T[:,-1]
    active=(signs[K['gid']]*K['scales']>0)
    R=V[:,active]@F[active]; R[:,-1]+=D['b2']
    L=[]; U=[]
    for j in range(192):
        rl=linprog(R[j,:12],A_ub=P,b_ub=pb,bounds=list(zip(lo,hi)),method='highs')
        ru=linprog(-R[j,:12],A_ub=P,b_ub=pb,bounds=list(zip(lo,hi)),method='highs')
        assert rl.success and ru.success
        L.append(rl.fun+R[j,-1]); U.append(-ru.fun+R[j,-1])
    return dict(signs=signs,active=active,R=R,L=np.array(L),U=np.array(U),P=P,pb=pb,margin=margin)
def counts(state):
    return {k:int(np.sum(v)) for k,v in state.items()}
'''
open('/work/region_analysis.py','w').write(code)
exec(compile(code,'region_analysis.py','exec'))
state=initial()
H=dict(np.load('/work/region0.npz'))
print('region 0',analyze_region(H,state),counts(state))
for n in range(1,13):
    H=make_region(7123+n)
    np.savez('/work/region%d.npz'%n,**H)
    targets=analyze_region(H,state)
    print('region',n,'margin',H['margin'],'kinks',targets,'remaining',counts(state))
np.savez('/work/candidates.npz',**state)
print('remaining singleton first',np.flatnonzero(state['s1']).tolist())
print('remaining first-first',list(zip(*np.nonzero(state['p11']))))
print('remaining singleton second',np.flatnonzero(state['s2']).tolist())
print('remaining mixed pairs',list(zip(*np.nonzero(state['p12'])))[:100])

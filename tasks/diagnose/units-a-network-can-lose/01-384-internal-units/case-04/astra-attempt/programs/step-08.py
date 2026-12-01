# WHY: Build full activation-region LPs and symbolic kink tests that can rule out silent removal sets without evaluating any input.
import numpy as np
from scipy.optimize import linprog
from pathlib import Path
code = r'''
import numpy as np
from scipy.optimize import linprog
z=np.load('/work/source_weights.npz')
can=np.load('/work/canonical.npz')
R=can['R']; gid=can['gid']; scale=can['scale']
A1=np.c_[z['W1'],z['b1']]
W2=z['W2']; w=z['W3'].ravel(); lo=z['lo']; hi=z['hi']
n=len(R)
def make_cell(seed,target=None):
    rng=np.random.default_rng(seed)
    order=rng.permutation(n).tolist()
    pref=rng.choice([-1,1],n)
    if target is not None:
        k,v=target; order.remove(k); order.insert(0,k); pref[k]=v
    rows=[]; rhs=[]
    for d in range(12):
        a=np.zeros(13); a[d]=1; a[12]=1; rows.append(a); rhs.append(hi[d])
        a=np.zeros(13); a[d]=-1; a[12]=1; rows.append(a); rhs.append(-lo[d])
    signs=np.zeros(n,int)
    obj=np.r_[np.zeros(12),-1.]
    for k in order:
        trials=[]
        for v in [pref[k],-pref[k]]:
            row=np.r_[-v*R[k,:12],1.]
            rr=linprog(obj,A_ub=rows+[row],b_ub=rhs+[v*R[k,-1]],
                       bounds=[(None,None)]*12+[(0,None)],method='highs')
            margin=-rr.fun if rr.success else -np.inf
            trials.append((margin,v,row))
            if margin>1e-6: break
        margin,v,row=max(trials,key=lambda t:t[0])
        if margin<1e-9: raise RuntimeError(('no strict region',seed,k,margin))
        signs[k]=v; rows.append(row); rhs.append(v*R[k,-1])
    return signs,float(margin)
def region_forms(signs):
    active=(signs[gid]*scale)>0
    H=A1*active[:,None]
    F=W2@H; F[:,-1]+=z['b2']
    return active,H,F
def region_bounds(signs,F):
    Ab=-signs[:,None]*R[:,:12]; bb=signs*R[:,-1]
    bounds=list(zip(lo,hi)); l=[];u=[]
    for f in F:
        mn=linprog(f[:12],A_ub=Ab,b_ub=bb,bounds=bounds,method='highs')
        mx=linprog(-f[:12],A_ub=Ab,b_ub=bb,bounds=bounds,method='highs')
        assert mn.success and mx.success
        l.append(mn.fun+f[-1]); u.append(-mx.fun+f[-1])
    return np.array(l),np.array(u)
def useful_kinks(F,l,u):
    out=[]
    for p in np.flatnonzero((l < -1e-5)&(u > 1e-5)):
        P=F[p]; k=np.argmax(abs(P[:12]))
        residual=F*P[k]-F[:,k,None]*P
        matches=np.all(residual==0,axis=1)
        jump=np.sum(w[matches]*abs(F[matches,k]))
        if jump!=0: out.append(int(p))
    return out
def apply_region(state,signs,margin,max_kinks=4):
    active,H,F=region_forms(signs)
    l,u=region_bounds(signs,F)
    state['live2'] |= u>1e-5
    G=w[:,None]*F
    live=(u>1e-5)
    for a,b in zip(*np.where(np.triu(state['pairs2'],1))):
        if live[a] or live[b]:
            if w[a]*w[b]>=0 or np.any(G[a]+G[b]!=0):
                state['pairs2'][a,b]=False
    kinks=useful_kinks(F,l,u)
    counts=[]
    for p in kinks[:max_kinks]:
        P=F[p]; k=np.argmax(abs(P[:12]))
        Q=F*P[k]-F[:,k,None]*P
        V=H*P[k]-H[:,k,None]*P
        for i in np.flatnonzero(state['single1'] & active):
            matches=np.all(Q==W2[:,i,None]*V[i],axis=1)
            if not matches.any(): state['single1'][i]=False
        for i,j in zip(*np.where(np.triu(state['pairs1'],1))):
            if not (active[i] or active[j]): continue
            delta=W2[:,i,None]*V[i]+W2[:,j,None]*V[j]
            if not np.any(np.all(Q==delta,axis=1)):
                state['pairs1'][i,j]=False
        counts.append((p,int(state['single1'].sum()),int(state['pairs1'].sum())))
    print('region margin',margin,'active L1',active.sum(),'live L2',live.sum(),
          'crossing uncancelled kinks',len(kinks),'after tests',counts,flush=True)
    state['signs']=np.vstack([state['signs'],signs])
    state['margins']=np.r_[state['margins'],margin]
    return state
def initial_state():
    return dict(single1=np.ones(192,bool),pairs1=np.triu(np.ones((192,192),bool),1),
                pairs2=np.triu(np.ones((192,192),bool),1),live2=np.zeros(192,bool),
                signs=np.empty((0,n),int),margins=np.empty(0))
'''
Path('/work/region_analysis.py').write_text(code)
exec(code)
state=initial_state()
for seed in [7,13,29]:
    signs,margin=make_cell(seed)
    state=apply_region(state,signs,margin)
np.savez('/work/region_state.npz',**state)
print("remaining first singles (also unresolved cross-layer sets)",np.flatnonzero(state['single1']).tolist())
print("remaining first pairs",state['pairs1'].sum())
print("L2 not yet certified live",np.flatnonzero(~state['live2']).tolist())
print("remaining L2 pairs",state['pairs2'].sum())

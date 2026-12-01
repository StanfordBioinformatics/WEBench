# WHY: Certify necessary conditions for silence on an open activation region using exact dyadic hyperplane identities.
import numpy as np
from pathlib import Path
code = r'''
import numpy as np
from scipy.optimize import linprog
D=np.load('/work/weights.npz'); S=np.load('/work/symbolic.npz')
A=np.column_stack((D['W1'],D['b1']))
def kink_mask(cell,j,verbose=True):
    active=cell['active']; Q=cell['Q']; a=A*active[:,None]
    pivot=int(np.argmax(abs(Q[j])))
    coords=np.array([v for v in range(13) if v!=pivot])
    # Long-double arithmetic verifies that the float64 projected coefficients are exact.
    pwide=np.longdouble(Q[j,pivot])*a[:,coords].astype(np.longdouble)-a[:,pivot,None].astype(np.longdouble)*Q[j,coords].astype(np.longdouble)
    vwide=np.longdouble(Q[j,pivot])*Q[:,coords].astype(np.longdouble)-Q[:,pivot,None].astype(np.longdouble)*Q[j,coords].astype(np.longdouble)
    P=np.asarray(pwide,dtype=float); V=np.asarray(vwide,dtype=float)
    assert np.all(P.astype(np.longdouble)==pwide) and np.all(V.astype(np.longdouble)==vwide)
    assert np.array_equal(np.flatnonzero(np.all(V==0,axis=1)),np.array([j])), 'original kink not unique'
    R=D['W2'][j,:,None]*P
    allowed=np.ones((1536,1536),dtype=bool)
    for q in range(12):
        allowed &= R[:,q,None]+R[None,:,q]==0
    ids=np.flatnonzero(active); inactive=np.flatnonzero(~active)
    # A zero sentinel represents no first-layer deletion, or an inactive unit.
    ids2=np.r_[ids,-1]
    pc=P[ids]
    keycoords=np.argsort(np.max(abs(V),axis=0)/(1+np.max(abs(P),axis=0)))[-2:]
    extras=[]; searched=0
    for t in range(1536):
        if t==j: continue
        R0=D['W2'][t,ids,None]*pc
        v=V[t]
        if np.any(abs(v)>2*np.max(abs(R0),axis=0)):
            continue
        searched+=1
        # Check exact representability of the products used in the identity test.
        assert np.all(R0.astype(np.longdouble)==D['W2'][t,ids,None].astype(np.longdouble)*pc.astype(np.longdouble))
        rr=np.vstack((R0,np.zeros((1,12))))
        lookup={}
        for p,i in enumerate(ids2):
            key=tuple(rr[p,keycoords])
            lookup.setdefault(key,[]).append(p)
        for p,i in enumerate(ids2):
            key=tuple(v[keycoords]-rr[p,keycoords])
            for q in lookup.get(key,[]):
                if q<p: continue
                k=ids2[q]
                if i==k and i!=-1:
                    continue  # a deletion set does not contain a unit twice
                if not np.array_equal(rr[p]+rr[q],v): continue
                extras.append((int(t),int(i),int(k)))
                if i==-1 and k==-1:
                    allowed[np.ix_(inactive,inactive)]=True
                    allowed[inactive,inactive]=True
                elif i==-1 or k==-1:
                    z=int(k if i==-1 else i)
                    allowed[z,inactive]=True; allowed[inactive,z]=True; allowed[z,z]=True
                else:
                    allowed[i,k]=allowed[k,i]=True
    if verbose:
        print('kink',j,'other rows searched',searched,'additional matches',extras[:20],
              'necessary pairs',np.count_nonzero(np.triu(allowed,1)),'singles',np.count_nonzero(np.diag(allowed)))
    return allowed

def make_cell(seed,target=None,maxcross=2):
    Z=S['Z']; m=len(Z); rng=np.random.default_rng(seed)
    order=rng.permutation(m)
    if target is not None:
        g=int(S['gi'][target]); order=np.r_[g,order[order!=g]]
    sign=np.zeros(m,dtype=int)
    AA=[]; bb=[]
    for k in range(12):
        a=np.zeros(13); a[k]=1; a[-1]=1
        AA.append(a); bb.append(D['hi'][k])
        a=np.zeros(13); a[k]=-1; a[-1]=1
        AA.append(a); bb.append(-D['lo'][k])
    AA=np.array(AA); bb=np.array(bb); objective=np.r_[np.zeros(12),-1.]
    for u,g in enumerate(order):
        sg=int(np.sign(S['ss'][target])) if target is not None and u==0 else int(rng.choice([-1,1]))
        scale=max(1.,float(np.max(abs(Z[g,:12]))))
        def branch(sg):
            row=np.r_[-sg*Z[g,:12],scale]; rhs=sg*Z[g,12]
            mat=np.vstack((AA,row)); b=np.r_[bb,rhs]
            res=linprog(objective,A_ub=mat,b_ub=b,bounds=[(None,None)]*12+[(0,None)],method='highs')
            return mat,b,res
        mat,b,res=branch(sg)
        if not res.success or -res.fun<1e-7:
            sg=-sg; mat,b,res=branch(sg)
        assert res.success and -res.fun>1e-8
        AA=mat; bb=b; sign[g]=sg; margin=-res.fun
    active=sign[S['gi']]*np.sign(S['ss'])>0
    if target is not None: assert active[target]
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
        if lower<-.001 and upper>.001:
            cross.append((int(j),lower,upper))
            if len(cross)>=maxcross: break
    return dict(sign=sign,active=active,Q=Q,cross=np.array(cross).reshape((-1,3)),margin=margin)
'''
Path('/work/region_proof.py').write_text(code)
exec(code)
cell=np.load('/work/cell_0.npz')
mask=np.ones((1536,1536),dtype=bool)
for j in cell['cross'][:,0].astype(int):
    mask &= kink_mask(cell,j)
print('surviving first pairs',np.count_nonzero(np.triu(mask,1)),'first/mixed singles',sum(np.diag(mask)))
np.save('/work/first_pair_mask.npy',mask)
np.save('/work/covered_active.npy',cell['active'])

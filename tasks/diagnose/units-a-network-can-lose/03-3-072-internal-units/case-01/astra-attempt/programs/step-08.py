# WHY: Implement activation-region LP analysis and exact integer coefficient tests for completeness.
code = r'''
import numpy as np, pickle, time
from scipy.optimize import linprog
from collections import defaultdict

def initialize(W,s):
    Ai=np.rint(np.column_stack([W['W1'],W['b1']])*64).astype(np.int64)
    Vi=np.rint(W['W2']*128).astype(np.int64)
    bi=np.rint(W['b2']*8192).astype(np.int64)
    return Ai,Vi,bi

def make_cell(W,s,seed,force=None):
    rng=np.random.default_rng(seed)
    K=s['K']; A=K[:,:12]; b=K[:,12]
    n=len(K)
    order=rng.permutation(n).tolist()
    if force is not None:
        g,sgn=force
        order.remove(g); order.insert(0,g)
    width=W['hi']-W['lo']
    # x lies strictly inside the box when t>0.
    rows=[]; rhs=[]
    for q in range(12):
        r=np.zeros(13); r[q]=1; r[12]=width[q]
        rows.append(r); rhs.append(W['hi'][q])
        r=np.zeros(13); r[q]=-1; r[12]=width[q]
        rows.append(r); rhs.append(-W['lo'][q])
    signs=np.zeros(n,dtype=np.int8)
    objective=np.r_[np.zeros(12),-1.]
    norm=2.**np.ceil(np.log2(np.max(abs(A),axis=1)))
    for g in order:
        sg=int(rng.choice([-1,1]))
        if force is not None and g==force[0]: sg=force[1]
        for attempt in range(2):
            row=np.r_[-sg*A[g],norm[g]]
            r=linprog(objective,A_ub=np.array(rows+[row]),
                      b_ub=np.r_[rhs,sg*b[g]],
                      bounds=[(None,None)]*12+[(0,.5)],method='highs')
            if r.success and r.x[-1]>1e-10: break
            sg=-sg
        assert r.success and r.x[-1]>1e-10
        signs[g]=sg; rows.append(row); rhs.append(sg*b[g])
    M=-signs[:,None]*A; v=signs*b
    return dict(signs=signs,M=M,v=v,margin=r.x[-1],seed=seed,force=force)

def coefficients(W,s,cell,Ai,Vi,bi):
    active=(cell['signs'][s['unit_group']]==s['unit_sign'])
    AA=Ai*active[:,None]
    F=Vi@AA
    F[:,12]+=bi
    return active,AA,F

def extrema(W,cell,F,j,both=False):
    kw=dict(A_ub=cell['M'],b_ub=cell['v'],bounds=list(zip(W['lo'],W['hi'])),method='highs')
    c=F[j,:12].astype(float)/8192
    rmax=linprog(-c,**kw)
    assert rmax.success
    upper=-rmax.fun+F[j,12]/8192
    if not both: return upper
    rmin=linprog(c,**kw); assert rmin.success
    lower=rmin.fun+F[j,12]/8192
    return lower,upper

def layer2_exclusions(W,cell,F,remaining):
    # If a unit is positive somewhere on this open first-layer cell,
    # cancellation with another output term requires their weighted affine
    # forms to agree exactly and their output signs to oppose.
    wi=np.rint(abs(W['W3'][0])*16).astype(np.int64)
    H=F*wi[:,None]
    classes=defaultdict(list)
    for j,row in enumerate(H): classes[tuple(row)].append(j)
    eliminated=[]; vals={}
    for j in sorted(remaining):
        partners=[k for k in classes[tuple(H[j])] if W['W3'][0,k]*W['W3'][0,j]<0]
        if partners: continue
        u=extrema(W,cell,F,j)
        vals[j]=u
        if u>1e-7: eliminated.append(j)
    return eliminated,vals

def find_kink(W,cell,F,seed):
    # A unique, nonzero second-layer kink is an invariant any silent removal must preserve.
    rng=np.random.default_rng(seed)
    for j in rng.permutation(1536):
        if j in [316,326,365,975,1186]: continue
        low,up=extrema(W,cell,F,j,both=True)
        if low < -1e-7 and up > 1e-7:
            return int(j),float(low),float(up)
    return None

def kink_filter(W,AA,F,Vi,j,pairs,singles):
    # Exact quotient projection modulo original affine preactivation F_j.
    pivot=int(np.argmax(abs(F[j])))
    cols=[q for q in range(13) if q!=pivot]
    P=F[j,pivot]*AA[:,cols]-AA[:,pivot,None]*F[j,cols]
    Q=F[j,pivot]*F[:,cols]-F[:,pivot,None]*F[j,cols]
    # Explicit overflow guard: all products/sums used here stay in int64.
    assert float(np.max(abs(F)))*float(np.max(abs(F[j])))*2 < 2**62
    assert float(np.max(abs(P)))*float(np.max(abs(Vi)))*2 < 2**62
    # Check that no other original row has the same kink hyperplane.
    same=np.flatnonzero(np.all(Q==0,axis=1))
    assert same.tolist()==[j], (j,same)
    activeids=np.flatnonzero(np.any(AA!=0,axis=1))
    # For k != j, could removing one/two first-layer units create this kink?
    # Solve v_i+v_l=Q_k by exact two-coordinate hashing, then all-coordinate checks.
    cross=[]
    for k in range(1536):
        if k==j: continue
        V=Vi[k,activeids,None]*P[activeids]
        V=np.vstack([V,np.zeros((1,len(cols)),dtype=np.int64)])
        ids=np.r_[activeids,-1] # -1 means no first-layer deletion / inactive unit.
        table=defaultdict(list)
        for t in range(len(ids)):
            table[(int(V[t,0]),int(V[t,1]))].append(t)
        target=Q[k]
        for t in range(len(ids)):
            key=(int(target[0]-V[t,0]),int(target[1]-V[t,1]))
            if key not in table: continue
            for u in table[key]:
                if u<t or (ids[t]==ids[u] and ids[t]>=0): continue
                if np.array_equal(V[t]+V[u],target):
                    cross.append((int(k),int(ids[t]),int(ids[u])))
    if cross:
        return dict(cross=cross,j=j) # Do not prune without accounting for these matches.
    V=Vi[j,:,None]*P
    # The only remaining possible source of the original kink is row j itself.
    # Its projection must be unchanged after the intervention.
    zero=np.all(V==0,axis=1)
    singles &= zero
    allowed=np.ones_like(pairs,dtype=bool)
    for q in range(V.shape[1]):
        allowed &= (V[:,q,None]+V[None,:,q]==0)
    pairs &= allowed
    return dict(cross=[],j=j,pivot=pivot,zero=int(zero.sum()),
                pairs=int(np.triu(pairs,1).sum()),singles=int(singles.sum()))
'''
open('/work/region_certify.py','w').write(code)
print('Wrote activation-region certificate module.')

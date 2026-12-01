# WHY: Construct full-dimensional activation regions by LP splitting and exclude silent sets using symbolic kink identities.
import numpy as np, json
from scipy.optimize import linprog
from pathlib import Path
code = r'''
import numpy as np
from scipy.optimize import linprog
Z=np.load("/work/source_weights.npz"); RED=np.load("/work/reduced.npz")
F=np.c_[Z["W1"],Z["b1"]]; C=Z["W2"]; v=Z["W3"][0]
R=RED["R"]; gi=RED["gi"]; scales=RED["scale"]
lo,hi=Z["lo"],Z["hi"]; m=len(R)
def margin(signs):
    chosen=np.flatnonzero(signs)
    s=signs[chosen]
    A=np.r_[np.c_[np.eye(12),np.ones(12)],np.c_[-np.eye(12),np.ones(12)],
            np.c_[-s[:,None]*R[chosen,:12],np.sum(abs(R[chosen,:12]),axis=1)]]
    b=np.r_[hi,-lo,s*R[chosen,12]]
    res=linprog(np.r_[np.zeros(12),-1.],A_ub=A,b_ub=b,
                bounds=[(None,None)]*12+[(0,None)],method="highs")
    return -res.fun if res.success else -np.inf
def region(seed,initial=None):
    rng=np.random.default_rng(seed)
    signs=np.zeros(m) if initial is None else initial.astype(float).copy()
    assert margin(signs)>1e-8
    for g in rng.permutation(np.flatnonzero(signs==0)):
        signs[g]=rng.choice([-1,1])
        if margin(signs)<=1e-8: signs[g]*=-1
        assert margin(signs)>1e-8
    s1=(signs[gi]*scales>0)
    M=s1[:,None]*F
    P=C@M; P[:,12]+=Z["b2"]
    A=-signs[:,None]*R[:,:12]; b=signs*R[:,12]
    return signs,M,P,A,b
def row_bounds(P,A,b):
    LB=np.empty(192); UB=np.empty(192)
    for j in range(192):
        ra=linprog(P[j,:12],A_ub=A,b_ub=b,bounds=list(zip(lo,hi)),method="highs")
        rb=linprog(-P[j,:12],A_ub=A,b_ub=b,bounds=list(zip(lo,hi)),method="highs")
        assert ra.success and rb.success
        LB[j]=ra.fun+P[j,12]; UB[j]=-rb.fun+P[j,12]
    return LB,UB
def ff_filter(pairs,M,P,anchors):
    for j in anchors:
        if len(pairs)==0: break
        p=P[j]; pivot=np.argmax(abs(p)); a,b=pairs.T
        # Verify that the original hyperplane has a nonzero net kink.
        same=np.all(P*p[pivot]==P[:,pivot,None]*p,axis=1)&(P[:,pivot]!=0)
        kink=np.sum(v[same]*abs(P[same,pivot]/p[pivot]))
        if kink==0: continue
        match=np.ones((192,len(pairs)),bool)
        cols=[k for k in range(13) if k!=pivot]
        for k in cols:
            e=P[:,k]*p[pivot]-P[:,pivot]*p[k]
            d=M[:,k]*p[pivot]-M[:,pivot]*p[k]
            val=e[:,None]-C[:,a]*d[a]-(a!=b)*C[:,b]*d[b]
            match&=(val==0)
            if not match.any(): break
        qpivot=P[:,pivot,None]-C[:,a]*M[a,pivot]-(a!=b)*C[:,b]*M[b,pivot]
        match&=(qpivot!=0)
        pairs=pairs[np.any(match,axis=0)]
    return pairs
def ss_filter(ss,P,UB):
    weighted=v[:,None]*P
    cancel=np.all(weighted[:,None,:]+weighted[None,:,:]==0,axis=2)&(v[:,None]*v[None,:]<0)
    live=UB>1e-6
    ss &= (~(live[:,None]|live[None,:]))|cancel
    return ss
'''
Path("/work/region_analysis.py").write_text(code)
exec(code)
pairs=np.array([(i,j) for i in range(192) for j in range(i,192)])
ss=np.triu(np.ones((192,192),bool))
regions=[]
for seed in range(5):
    signs,M,P,A,b=region(1000+seed)
    LB,UB=row_bounds(P,A,b)
    cross=np.flatnonzero((LB < -1e-6)&(UB>1e-6))
    anchors=[j for j in [93,180,0,1,2,3,4] if j in cross]
    anchors+= [int(j) for j in cross if j not in anchors][:6]
    before=len(pairs)
    pairs=ff_filter(pairs,M,P,anchors)
    ss=ss_filter(ss,P,UB)
    regions.append(signs)
    print("region",seed,"margin",margin(signs),"active first",int(np.sum(np.any(M!=0,axis=1))),
          "crossing second",len(cross),"anchors",anchors,
          "first sets",before,"->",len(pairs),"second sets",int(ss.sum()))
np.savez("/work/region_state.npz",pairs=pairs,ss=ss,regions=np.array(regions))
print("remaining first singleton candidates",pairs[pairs[:,0]==pairs[:,1]].tolist())
print("remaining second unit indices",np.flatnonzero(np.any(ss,axis=0)|np.any(ss,axis=1)).tolist())
print("remaining first pairs (if few)",pairs.tolist() if len(pairs)<50 else "many")

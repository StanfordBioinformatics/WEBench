# WHY: Build reusable algebraic activation-region checks for silent sets; modular inequalities give exact non-proportionality certificates.
from pathlib import Path
Path("/work/region_checks.py").write_text(r'''
import numpy as np
from scipy.optimize import linprog
from collections import defaultdict
def analyze(w,c,region,state=None):
    n=768
    if state is None:
        fp=np.triu(np.ones((n+1,n+1),dtype=bool),1)
        mixed=np.ones((n,n),dtype=bool)
        sp=np.triu(np.ones((n,n),dtype=bool),1)
        positive=np.zeros(n,dtype=bool)
    else:
        fp,mixed,sp,positive=[state[k].copy() for k in ["fp","mixed","sp","positive"]]
    branch,T,target=[region[k] for k in ["branch","T","target"]]; target=int(target)
    R=c["R"]; Z=np.c_[w["W1"],w["b1"]]
    active=np.where(c["scale"]>0,branch[c["inds"]],1-branch[c["inds"]]).astype(bool)
    # Every modular computation is on exactly integral scalings of dyadic coefficients.
    scale=2**20; prime=1000003
    def modcoeff(a):
        b=a*scale
        assert np.array_equal(b,np.rint(b))
        return np.rint(b).astype(np.int64)%prime
    ti=modcoeff(T); zi=modcoeff(Z)
    wi=(modcoeff(w["W2"])*pow(scale,-1,prime))%prime
    pivot=int(np.flatnonzero(ti[target])[0])
    qs=[k for k in range(13) if k!=pivot][:2]
    def project(M):
        return (M[:,qs]*ti[target,pivot]-M[:,pivot,None]*ti[target,qs])%prime
    V=project(ti); B=project(zi)
    original_aligned=np.where(np.all(V==0,axis=1))[0]
    assert np.array_equal(original_aligned,[target]),original_aligned
    B[~active]=0
    B=np.vstack([B,np.zeros((1,2),dtype=np.int64)])
    wi=np.c_[wi,np.zeros(n,dtype=np.int64)]
    allowed=np.zeros_like(fp)
    match=np.zeros((n,n),dtype=bool) # first deletion i -> matching second row k
    for k in range(n):
        effects=(wi[k,:,None]*B)%prime
        keys=effects[:,0]*prime+effects[:,1]
        groups=defaultdict(list)
        for i,key in enumerate(keys):
            groups[int(key)].append(i)
        complements=(V[k]-effects)%prime
        wanted=complements[:,0]*prime+complements[:,1]
        for i,key in enumerate(wanted):
            js=groups.get(int(key))
            if js is not None:
                allowed[i,js]=True
        match[:,k]=np.all(effects[:n]==V[k],axis=1)
    fp &= allowed
    nm=match.sum(axis=1)
    mixed[nm==0,:]=False
    for i in np.where(nm==1)[0]:
        mixed[i,np.flatnonzero(match[i])[0]]=False
    # LP maxima of affine forms on the whole first activation region.
    signs=2*branch-1
    C=-signs[:,None]*R[:,:12]; cr=signs*R[:,-1]
    upper=np.empty(n)
    for j in range(n):
        res=linprog(-T[j,:12],A_ub=C,b_ub=cr,
                    bounds=list(zip(w["lo"],w["hi"])),method="highs")
        assert res.success,res.message
        upper[j]=-res.fun+T[j,-1]
    pos=upper>1e-7
    # If h2_j is positive on an open part of this region, any silent
    # second-only pair must have exactly opposite weighted affine coefficients.
    H=w["W3"].ravel()[:,None]*T
    for j in np.where(pos)[0]:
        same=np.all(H==-H[j],axis=1)
        sp[j,:]&=same
        sp[:,j]&=same
    positive |= pos
    print("region",target,"active first",int(active.sum()),
          "first pair/single candidates",int(fp.sum()),
          "mixed candidates",int(mixed.sum()),
          "second pair candidates",int(sp.sum()),
          "positive second covered",int(positive.sum()))
    return dict(fp=fp,mixed=mixed,sp=sp,positive=positive,upper=upper)
''')
import sys,time,numpy as np
sys.path.insert(0,"/work")
from region_checks import analyze
w=np.load("/work/source_weights.npz");c=np.load("/work/canonical.npz")
start=time.time()
state=analyze(w,c,np.load("/work/region0.npz"))
np.savez("/work/candidate_state.npz",**state)
print("analysis time",time.time()-start)

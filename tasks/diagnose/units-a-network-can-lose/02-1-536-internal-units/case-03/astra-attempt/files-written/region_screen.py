
import numpy as np
from scipy.optimize import linprog
from fractions import Fraction
P=2147483647
def certify_kink(cell,j,d):
    F=cell["F"]; f=F[j]
    eq=np.r_[f[:12]/8192.,0.][None,:]
    res=linprog(np.r_[np.zeros(12),-1.],A_ub=cell["AA"],b_ub=cell["bb"],
                A_eq=eq,b_eq=[-f[12]/8192.],
                bounds=[(None,None)]*12+[(0,None)],method="highs")
    assert res.success and res.x[-1]>1e-9
    x=[Fraction(int(round(t*2**32)),2**32) for t in res.x[:12]]
    pivot=int(np.argmax(abs(f[:12])))
    x[pivot]=(-Fraction(int(f[12]))-sum(Fraction(int(f[k]))*x[k]
                  for k in range(12) if k!=pivot))/int(f[pivot])
    assert all(Fraction(float(d["lo"][k]))<x[k]<Fraction(float(d["hi"][k])) for k in range(12))
    base=np.rint(np.load("/work/canonical.npz")["base"]*64).astype(np.int64)
    for s,z in zip(cell["signs"],base):
        assert int(s)*(sum(int(z[k])*x[k] for k in range(12))+int(z[12]))>0
    assert sum(int(f[k])*x[k] for k in range(12))+int(f[12])==0
    return float(res.x[-1])
def screen(cell,state,js,d):
    F=cell["F"];Q=cell["Q"];C=np.rint(d["W2"]*128).astype(np.int64)
    v=np.rint(d["W3"][0]*16).astype(np.int64)
    G=F*v[:,None]
    rows={tuple(g):i for i,g in enumerate(G)}
    for j in np.flatnonzero(cell["upper"]>1e-7):
        if tuple(-G[j]) not in rows:
            if not state["second_excluded"][j]:
                certify_positive(cell,int(j),d)
                state["second_excluded"][j]=True
    for j in js:
        margin=certify_kink(cell,int(j),d)
        f=F[j];pivot=int(np.flatnonzero(f%P)[0])
        axes=[r for r in range(13) if r!=pivot]
        Hfull=(F[:,axes]*f[pivot]-F[:,pivot,None]*f[axes])%P
        assert np.array_equal(np.flatnonzero(np.all(Hfull==0,axis=1)),[j])
        axes=axes[:2]
        H=(F[:,axes]*f[pivot]-F[:,pivot,None]*f[axes])%P
        U=(Q[:,axes]*f[pivot]-Q[:,pivot,None]*f[axes])%P
        union=np.zeros((768,768),dtype=bool)
        matches=np.zeros((768,768),dtype=bool)
        for k in range(768):
            V=(C[k,:,None]*U)%P
            matches[:,k]=np.all(V==H[k],axis=1)
            keys=V[:,0]*P+V[:,1]
            targets=(H[k]-V)%P
            targetkeys=targets[:,0]*P+targets[:,1]
            buckets={}
            for i,key in enumerate(keys):
                buckets.setdefault(int(key),[]).append(i)
            for i,key in enumerate(targetkeys):
                partners=buckets.get(int(key))
                if partners is not None:
                    union[i,partners]=True
        state["pairs"] &= union
        n=matches.sum(axis=1)
        state["singles"] &= n>0
        state["cross"] &= (n[:,None]>=2)|((n[:,None]==1)&~matches)
        print("kink",int(j),"certified margin",margin,
              "remaining first singles/pairs/cross",
              int(state["singles"].sum()),int(state["pairs"].sum()),
              int(state["cross"].sum()),flush=True)
    return state

def certify_positive(cell,j,d):
    f=cell["F"][j]
    row=np.r_[-f[:12]/8192.,1.]
    res=linprog(np.r_[np.zeros(12),-1.],
                A_ub=np.r_[cell["AA"],row[None]],
                b_ub=np.r_[cell["bb"],f[12]/8192.],
                bounds=[(None,None)]*12+[(0,None)],method="highs")
    assert res.success and res.x[-1]>1e-10
    den=2**32
    xi=np.rint(res.x[:12]*den).astype(np.int64)
    assert np.all(xi>d["lo"]*den) and np.all(xi<d["hi"]*den)
    base=np.rint(np.load("/work/canonical.npz")["base"]*64).astype(np.int64)
    assert np.all(cell["signs"]*(base[:,:12]@xi+base[:,12]*den)>0)
    assert sum(int(f[k])*int(xi[k]) for k in range(12))+int(f[12])*den>0
    return xi

def make_cell(seed,state,forced_unit=None):
    d=np.load("/work/source_arrays.npz");q=np.load("/work/canonical.npz")
    z=np.load("/work/second_lp.npz")
    a=q["base"][:,:12];b=q["base"][:,12];lo=d["lo"];hi=d["hi"];m=len(a)
    an=a/(z["u"]-z["l"])[:,None];bn=b/(z["u"]-z["l"])
    AA=np.r_[np.c_[np.eye(12),hi-lo],np.c_[-np.eye(12),hi-lo]]
    bb=np.r_[hi,-lo]
    rng=np.random.default_rng(seed);order=rng.permutation(m).tolist()
    forced={}
    if forced_unit is not None:
        g=int(q["gi"][forced_unit]);forced[g]=int(q["signs"][forced_unit])
        order.remove(g);order=[g]+order
    signs=np.zeros(m,dtype=int);obj=np.r_[np.zeros(12),-1.]
    for g in order:
        candidates=[]
        for sg in ([forced[g]] if g in forced else [-1,1]):
            ar=np.r_[-sg*an[g],1.];br=sg*bn[g]
            rr=linprog(obj,A_ub=np.r_[AA,ar[None]],b_ub=np.r_[bb,br],
                       bounds=[(None,None)]*12+[(0,None)],method="highs")
            candidates.append((rr.fun if rr.success else np.inf,sg,ar,br,rr))
        _,sg,ar,br,rr=min(candidates,key=lambda t:t[0])
        assert rr.success and rr.x[-1]>1e-10
        signs[g]=sg;AA=np.r_[AA,ar[None]];bb=np.r_[bb,br]
    active=signs[q["gi"]]==q["signs"]
    Q=np.rint(np.c_[d["W1"],d["b1"]]*64).astype(np.int64)*active[:,None]
    C=np.rint(d["W2"]*128).astype(np.int64)
    F=C@Q;F[:,-1]+=np.rint(d["b2"]*8192).astype(np.int64)
    A=-signs[:,None]*an;rhs=signs*bn
    lower=np.full(768,np.nan);upper=np.full(768,np.nan);kinks=[]
    required=set(np.flatnonzero(~state["second_excluded"]).tolist())
    for j in range(768):
        if j not in required and len(kinks)>=3:continue
        f=F[j]/8192.
        rl=linprog(f[:12],A_ub=A,b_ub=rhs,bounds=list(zip(lo,hi)),method="highs")
        ru=linprog(-f[:12],A_ub=A,b_ub=rhs,bounds=list(zip(lo,hi)),method="highs")
        assert rl.success and ru.success
        lower[j]=rl.fun+f[-1];upper[j]=-ru.fun+f[-1]
        if lower[j]<-1e-7 and upper[j]>1e-7:kinks.append(j)
    assert len(kinks)>=3
    print("region seed",seed,"forced unit",forced_unit,"first active",active.sum(),
          "margin",rr.x[-1],"new positive candidates",
          np.sum((upper>1e-7)&~state["second_excluded"]),flush=True)
    return dict(signs=signs,active=active,Q=Q,F=F,A=A,rhs=rhs,lower=lower,upper=upper,
                kinks=np.array(kinks),AA=AA,bb=bb)

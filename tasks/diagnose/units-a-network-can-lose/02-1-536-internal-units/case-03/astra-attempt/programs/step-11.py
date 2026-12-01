# WHY: Add exact rational checks of LP witnesses and reusable activation-region construction.
from pathlib import Path
p=Path("/work/region_screen.py")
s=p.read_text()
s=s.replace('state["second_excluded"][j]=True',
'''if not state["second_excluded"][j]:
                certify_positive(cell,int(j),d)
                state["second_excluded"][j]=True''')
s += r'''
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
'''
p.write_text(s)
import numpy as np,sys
sys.path.insert(0,"/work")
from region_screen import screen
d=np.load("/work/source_arrays.npz");cell=np.load("/work/cell1.npz")
state={k:v for k,v in np.load("/work/screen_state.npz").items()}
state["second_excluded"][:]=False
state=screen(cell,state,[],d)
np.savez("/work/screen_state.npz",**state)
print("Exactly verified positive-region exclusions:",int(state["second_excluded"].sum()))

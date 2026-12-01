# WHY: Apply a necessary symbolic kink-preservation condition to every one- and two-unit removal.
from pathlib import Path
code = r'''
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
'''
Path("/work/region_screen.py").write_text(code)
import sys, numpy as np
sys.path.insert(0,"/work")
from region_screen import screen
d=np.load("/work/source_arrays.npz");cell=np.load("/work/cell1.npz")
state=dict(singles=np.ones(768,bool),pairs=np.triu(np.ones((768,768),bool),1),
           cross=np.ones((768,768),bool),second_excluded=np.zeros(768,bool))
state=screen(cell,state,cell["kinks"][:3],d)
np.savez("/work/screen_state.npz",**state)
print("Second units not yet excluded from second-only silent sets",
      np.flatnonzero(~state["second_excluded"]).tolist())

# WHY: Certify nonzero support and absence of pair cancellation for the three rare-active second-layer units.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np,sys
from scipy.optimize import linprog
from scipy import sparse
sys.path.insert(0,"/work")
from region_screen import certify_positive
d=np.load("/work/source_arrays.npz");q=np.load("/work/canonical.npz");z=np.load("/work/second_lp.npz")
state={k:v for k,v in np.load("/work/screen_state.npz").items()}
a=q["base"][:,:12];b=q["base"][:,12];R=q["R"];D=q["D"];m=len(a)
lo=d["lo"];hi=d["hi"];u=z["u"]
an=a/(z["u"]-z["l"])[:,None];bn=b/(z["u"]-z["l"])
patterns={140:[0,0,0,1,0],571:[1,1],629:[0,1,0,0]}
for j,bitlist in patterns.items():
    pos=np.flatnonzero(R[j]>0);bits=np.array(bitlist);sg=2*bits-1
    cx=D[j,:12]+(R[j,pos]*bits)@a[pos]
    c0=D[j,12]+(R[j,pos]*bits)@b[pos]
    ct=np.minimum(R[j],0)
    # Epigraphs lower-bound this concave expression on the chosen positive-hinge region.
    AA=np.r_[np.c_[a,-np.eye(m),np.zeros(m)],
             np.c_[np.eye(12),np.zeros((12,m)),hi-lo],
             np.c_[-np.eye(12),np.zeros((12,m)),hi-lo],
             np.r_[-cx,-ct,1.][None,:]]
    bb=np.r_[-b,hi,-lo,c0-1.]
    signs=np.zeros(m,dtype=int)
    for g,ss in zip(pos,sg):
        AA=np.r_[AA,np.r_[-ss*an[g],np.zeros(m),1.][None,:]]
        bb=np.r_[bb,ss*bn[g]];signs[g]=ss
    order=np.random.default_rng(4000+j).permutation(m)
    bounds=[(None,None)]*12+[(0,float(t)) for t in u]+[(0,None)]
    objective=np.r_[np.zeros(12+m),-1.]
    for g in order:
        if signs[g]:continue
        candidates=[]
        for ss in [-1,1]:
            ar=np.r_[-ss*an[g],np.zeros(m),1.];br=ss*bn[g]
            rr=linprog(objective,A_ub=sparse.csr_matrix(np.r_[AA,ar[None]]),
                       b_ub=np.r_[bb,br],bounds=bounds,method="highs")
            candidates.append((rr.fun if rr.success else np.inf,ss,ar,br,rr))
        _,ss,ar,br,rr=min(candidates,key=lambda t:t[0])
        assert rr.success and rr.x[-1]>1e-10
        signs[g]=ss;AA=np.r_[AA,ar[None]];bb=np.r_[bb,br]
    active=signs[q["gi"]]==q["signs"]
    Q=np.rint(np.c_[d["W1"],d["b1"]]*64).astype(np.int64)*active[:,None]
    C=np.rint(d["W2"]*128).astype(np.int64)
    F=C@Q;F[:,-1]+=np.rint(d["b2"]*8192).astype(np.int64)
    cellAA=np.r_[np.c_[np.eye(12),hi-lo],np.c_[-np.eye(12),hi-lo],
                 np.c_[-signs[:,None]*an,np.ones(m)]]
    cellbb=np.r_[hi,-lo,signs*bn]
    cell=dict(signs=signs,active=active,Q=Q,F=F,AA=cellAA,bb=cellbb)
    witness=certify_positive(cell,j,d)
    v=np.rint(d["W3"][0]*16).astype(np.int64)
    G=v[:,None]*F
    partners=np.flatnonzero(np.all(G==-G[j],axis=1))
    assert len(partners)==0
    state["second_excluded"][j]=True
    np.savez(f"/work/positive_cell_{j}.npz",**cell,positive_witness_numerator=witness)
    print("Second row",j,"positive region certified; no possible second-layer cancellation partner",
          "region margin",rr.x[-1],flush=True)
np.savez("/work/screen_state.npz",**state)
print("Only unresolved second rows",np.flatnonzero(~state["second_excluded"]).tolist())

# WHY: Construct a full-dimensional first-layer activation region by LP halfspace splitting, then analyze its exact affine formulas.
import numpy as np
from scipy.optimize import linprog
w=np.load("/work/weights.npz"); c=np.load("/work/canonical.npz")
T=c["T"]; m=len(T)
code=r'''
import numpy as np
from scipy.optimize import linprog
w=np.load("/work/weights.npz"); c=np.load("/work/canonical.npz")
T=c["T"]; m=len(T); A1=np.column_stack([w["W1"],w["b1"]])
def margin_lp(signs, extraA=None, extrab=None):
    ids=np.flatnonzero(signs)
    G=signs[ids,None]*T[ids]
    norms=np.sum(np.abs(G[:,:12]),axis=1)
    AA=np.column_stack([-G[:,:12],norms])
    bb=G[:,-1]
    # Strict box interior is also required.
    AA=np.vstack([AA,np.column_stack([np.eye(12),np.ones(12)]),
                     np.column_stack([-np.eye(12),np.ones(12)])])
    bb=np.r_[bb,w["hi"],-w["lo"]]
    if extraA is not None:
        AA=np.vstack([AA,np.column_stack([extraA,np.zeros(len(extraA))])])
        bb=np.r_[bb,extrab]
    return linprog(np.r_[np.zeros(12),-1.],A_ub=AA,b_ub=bb,
                   bounds=[(None,None)]*12+[(0,None)],method="highs")
def make_cell(prefer,order=None):
    if order is None:order=np.arange(m)
    signs=np.zeros(m,dtype=int)
    for j in order:
        signs[j]=prefer[j]
        r=margin_lp(signs)
        if not r.success or -r.fun<1e-7:
            signs[j]=-prefer[j]
            r=margin_lp(signs)
            assert r.success and -r.fun>1e-7,(j,r)
    return signs,-r.fun
def cell_data(signs):
    act=(signs[c["gid"]]*c["s"]>0)
    H=A1*act[:,None]
    G=w["W2"]@H
    G[:,-1]+=w["b2"]
    P=-signs[:,None]*T[:,:12]; q=signs*T[:,-1]
    return act,H,G,P,q
def cell_bounds(G,P,q):
    L=[]; U=[]
    for g in G:
        r=linprog(g[:12],A_ub=P,b_ub=q,bounds=list(zip(w["lo"],w["hi"])),method="highs")
        s=linprog(-g[:12],A_ub=P,b_ub=q,bounds=list(zip(w["lo"],w["hi"])),method="highs")
        assert r.success and s.success
        L.append(r.fun+g[-1]); U.append(-s.fun+g[-1])
    return np.array(L),np.array(U)
'''
open("/work/region_tools.py","w").write(code)
import sys
sys.path.insert(0,"/work")
from region_tools import make_cell,cell_data,cell_bounds
signs,margin=make_cell(np.ones(m,dtype=int))
act,H,G,P,q=cell_data(signs)
L,U=cell_bounds(G,P,q)
cross=np.flatnonzero((L<-1e-6)&(U>1e-6))
print("cell margin",margin,"active first",int(act.sum()),"positive-attainable second",int(np.sum(U>1e-6)))
print("crossing second-layer hyperplanes",cross.tolist())
print("crossing margins",[(int(j),float(L[j]),float(U[j])) for j in cross[:15]])
print("positive second rows",np.flatnonzero(U>1e-6).tolist())
np.savez("/work/cell0.npz",signs=signs,margin=margin,act=act,H=H,G=G,P=P,q=q,L=L,U=U)

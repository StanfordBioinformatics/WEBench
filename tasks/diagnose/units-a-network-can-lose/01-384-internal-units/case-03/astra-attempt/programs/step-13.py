# WHY: Verify exact rational feasibility certificates for all region-based exclusions and write the fully determined removable-unit vector.
import sys,numpy as np,pickle
from scipy.optimize import linprog
sys.path.insert(0,"/work")
from region_tools import *
from pair_cert import *
state=np.load("/work/pair_state.npz")
nc=int(np.load("/work/cell_count.npy"))
cells=[np.load(f"/work/cell{i}.npz") for i in range(nc)]
cases={(i,-1,0) for i in range(nc)}
for key in ["fcert","mcert"]:
    for i,j in state[key]:
        if i>=0:
            cases.add((int(i),int(j),1));cases.add((int(i),int(j),-1))
for pair,idx in zip(SP,state["scert"]):
    if idx<0:continue
    cell=cells[int(idx)]
    j=next(int(j) for j in pair if cell["U"][j]>1e-6)
    cases.add((int(idx),j,1))
certificates=[]
for idx,j,sgn in sorted(cases):
    cell=cells[idx]
    AA=np.vstack([cell["P"],np.eye(12),-np.eye(12)])
    bb=np.r_[cell["q"],w["hi"],-w["lo"]]
    if j>=0:
        AA=np.vstack([AA,-sgn*cell["G"][j,:12]])
        bb=np.r_[bb,sgn*cell["G"][j,-1]]
    norms=np.sum(np.abs(AA),axis=1)
    r=linprog(np.r_[np.zeros(12),-1.],
              A_ub=np.column_stack([AA,norms]),b_ub=bb,
              bounds=[(None,None)]*12+[(0,None)],method="highs")
    assert r.success and -r.fun>1e-10,(idx,j,sgn,r)
    den=2**40
    nums=np.rint(r.x[:12]*den).astype(np.int64).astype(object)
    Ai=np.rint(AA*8192).astype(np.int64).astype(object)
    bi=np.rint(bb*8192).astype(np.int64).astype(object)
    assert np.array_equal(np.asarray(Ai,dtype=float)/8192,AA)
    assert np.array_equal(np.asarray(bi,dtype=float)/8192,bb)
    slack=bi*den-Ai@nums
    assert all(v>0 for v in slack),(idx,j,sgn,min(slack))
    certificates.append(dict(cell=idx,row=j,sign=sgn,numerator=nums,denominator=den,
                             strict_slack_min=int(min(slack)),slack_denominator=den*8192))
with open("/work/exact_region_certificates.pkl","wb") as f:pickle.dump(certificates,f)
print("exact rational polyhedral feasibility certificates verified",len(certificates))
# Verify direct silent pair and exhaustiveness of the exclusion bookkeeping.
assert np.array_equal(w["W1"][114],2*w["W1"][38])
assert w["b1"][114]==2*w["b1"][38]
assert np.array_equal(w["W2"][:,38]+2*w["W2"][:,114],np.zeros(192))
dead=np.load("/work/deadrows.npz")["dead"]
assert FP[state["fp"]].tolist()==[[38,114]]
assert SP[state["sp"]].tolist()==list(map(list,itertools.combinations(dead.tolist(),2)))
assert not np.any(state["mixed"])
assert np.all(state["active1"])
assert np.array_equal(np.flatnonzero(~state["active2"]),dead)
# Check that the earlier integer determinant arithmetic is safely within int64.
maxg=max(float(np.max(np.abs(v["G"]*8192))) for v in cells)
maxh=float(np.max(np.abs(np.column_stack([w["W1"],w["b1"]])*64)))
maxc=float(np.max(np.abs(w["W2"]*128)))
safe_bound=2*maxg**2+4*maxc*maxh*maxg
assert safe_bound<2**63
print("integer determinant magnitude bound",safe_bound)
removable=np.zeros(384,dtype=np.float64)
removable[[38,114]]=1.
removable[192+dead]=1.
np.savez("/work/answer.npz",removable=removable)
print("removable hidden units",np.flatnonzero(removable).tolist())
print("silent singletons",len(dead),"silent pairs",1+len(dead)*(len(dead)-1)//2)
print("schema",removable.shape,removable.dtype,"ones",int(removable.sum()))

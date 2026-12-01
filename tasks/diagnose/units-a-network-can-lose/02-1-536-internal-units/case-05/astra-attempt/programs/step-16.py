# WHY: Verify exact rational LP witnesses for every positive second-layer unit and every kink certificate, checking only LP constraints and objectives.
import sys,numpy as np,json
from scipy.optimize import linprog
sys.path.insert(0,"/work")
from region_helpers import *
P=np.load("/work/progress.npz"); ncells=int(P["ncells"])
xd=2**36; eps=2.**-20
seen=np.zeros(768,dtype=bool); certs=[]; kink_count=0; smallest=np.inf
TI=T.astype(np.int64)
def certify(cell,j,direction):
    phases=cell["phases"].astype(np.int64); r=cell["R"][j]
    AA=-phases[:,None]*TI[:,:12]; bb=phases*TI[:,-1]
    res=linprog(direction*r[:12],A_ub=AA,b_ub=bb-eps*norm,
                bounds=list(zip(lo+eps*width,hi-eps*width)),method="highs")
    assert res.success
    xn=np.rint(res.x*xd).astype(np.int64)
    # Exact feasibility of the returned rational LP witness, strictly inside its activation cell.
    assert np.all(AA@xn < bb*xd)
    assert all(int(xn[k])>int(round(lo[k]*xd)) and int(xn[k])<int(round(hi[k]*xd)) for k in range(12))
    rd=1
    while np.any(r*rd!=np.rint(r*rd)): rd*=2
    rn=np.rint(r*rd).astype(np.int64)
    val_num=sum(int(rn[k])*int(xn[k]) for k in range(12))+int(rn[-1])*xd
    # direction=-1 requests a positive objective witness; +1 a negative one.
    assert direction*val_num<0
    return dict(row=int(j),direction=int(direction),x_numerators=xn.tolist(),
                x_denominator=xd,objective_numerator=val_num,objective_denominator=rd*xd)
for c in range(ncells):
    cell=dict(np.load("/work/cell%d.npz"%c))
    records=[]
    for j in np.flatnonzero((cell["maxs"]>1e-6)&~seen):
        record=certify(cell,int(j),-1)
        smallest=min(smallest,record["objective_numerator"]/record["objective_denominator"])
        records.append(record); seen[j]=True
    anchors=np.array([2,4]) if c==0 else cell.get("anchors",np.array([],dtype=int))
    for j in anchors:
        records.extend([certify(cell,int(j),1),certify(cell,int(j),-1)])
        kink_count+=1
    assert records or c in [7,8,9,10]
    certs.append(dict(cell=c,records=records))
assert np.array_equal(seen,P["positive"])
json.dump(certs,open("/work/exact_region_witnesses.json","w"))
print("Exactly certified positive units:",sum(seen))
print("Exactly certified crossing anchors:",kink_count)
print("Smallest positive LP objective certificate:",smallest)
print("Unactivated units:",np.flatnonzero(~seen).tolist())

# WHY: Bound the counter transition identities over their entire integer state domains.
# This is MILP verification of algebraic gate predicates, not network execution or fitting.
import numpy as np, json
from scipy.optimize import milp, Bounds, LinearConstraint

def certify(M,nb):
    # Variables: old bits, E, P, update predicates, candidate predicates,
    # new bits, and next pulse. All are binary.
    old = list(range(nb)); E=nb; P=nb+1
    update=list(range(nb+2,2*nb+2))
    cand=list(range(2*nb+2,3*nb+2))
    new=list(range(3*nb+2,4*nb+2))
    nextP=4*nb+2; N=nextP+1
    rows=[]; lo=[]; hi=[]
    def add(co,lower=-np.inf,upper=np.inf):
        row=np.zeros(N)
        for j,w in co.items(): row[j]+=w
        rows.append(row);lo.append(lower);hi.append(upper)
    def predicate(co,threshold,bvar):
        # Exact encoding: bvar=1 iff the integer affine expression >= threshold.
        Lmin=sum(min(0,w) for w in co.values())
        Lmax=sum(max(0,w) for w in co.values())
        c1=dict(co);c1[bvar]=c1.get(bvar,0)-(threshold-Lmin)
        add(c1,lower=Lmin)
        c2=dict(co);c2[bvar]=c2.get(bvar,0)-(Lmax-threshold+1)
        add(c2,upper=threshold-1)
    C={j:2**i for i,j in enumerate(old)}
    add(C,upper=M)
    co=dict(C);co[P]=-M;add(co,lower=0)
    co=dict(C);co[P]=-1;add(co,upper=M-1)
    D=dict(C);D[E]=1;D[P]=-M
    predicate(D,M,nextP)
    for i,j in enumerate(old):
        uc={E:1,P:i+1}
        uc.update({q:1 for q in old[:i]})
        predicate(uc,i+1,update[i])
        nc=({j:-2,P:2*(M%2)-1,E:1} if i==0 else {j:-1,P:-1})
        predicate(nc,0,cand[i])
        # new = candidate when update=1, otherwise old.
        q,n,u=new[i],cand[i],update[i]
        add({q:1,n:-1,u:1},upper=1)
        add({n:1,q:-1,u:1},upper=1)
        add({q:1,j:-1,u:-1},upper=0)
        add({j:1,q:-1,u:-1},upper=0)
    cons=LinearConstraint(np.array(rows),np.array(lo),np.array(hi))
    def extrema(co):
        obj=np.zeros(N)
        for j,w in co.items():obj[j]+=w
        results=[]
        for sign in [1,-1]:
            res=milp(sign*obj,integrality=np.ones(N),
                     bounds=Bounds(np.zeros(N),np.ones(N)),constraints=cons,
                     options={"mip_rel_gap":0.0})
            assert res.success, res.message
            results.append(float(sign*res.fun))
        return results
    difference={j:-w for j,w in D.items()}
    for i,j in enumerate(new):difference[j]=2**i
    difference_bounds=extrema(difference)
    count_bounds=extrema(D)
    adjacent_bounds=extrema({P:1,nextP:1})
    assert max(abs(v) for v in difference_bounds)<1e-7
    assert abs(count_bounds[0])<1e-7 and abs(count_bounds[1]-M)<1e-7
    assert adjacent_bounds[1] <= 1+1e-7
    return {"modulus":M,"new_count_minus_recurrence":difference_bounds,
            "next_count_range":count_bounds,
            "current_plus_next_pulse_range":adjacent_bounds}

certificates=[certify(55,6),certify(176,8)]
with open("/work/counter_certificates.json","w") as f:
    json.dump(certificates,f,indent=2)
for c in certificates:print(c)
print("Both counter recurrences verified over all valid counts and both event values.")
print("Their pulses cannot be consecutive, as required for the hold-register reduction.")

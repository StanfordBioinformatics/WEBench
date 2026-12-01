# WHY: Globally maximize individual second-layer differences by exact sign-region LPs, and analyze downstream weight sensitivity.
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack, eye
from itertools import product

D=np.load("/work/weights_copy.npz")
S=np.load("/work/algebra.npz")
L=np.load("/work/gate_lp_witnesses.npz")
G1,G2=S["groups1"],S["groups2"]
pairs=L["pairs"].astype(int)
n=len(G1)
# Algebraically align B's changed second-layer variables with A's corresponding variables.
mapping=np.arange(len(G2))
for a,b in pairs:
    mapping[b]=a
PB=S["B_P3"].copy()
PB[:,528:1040]=0
for k in range(len(G2)):
    PB[:,528+mapping[k]] += S["B_P3"][:,528+k]
PA=S["A_P3"]
# Compare third-layer affine rows up to positive scale.
import sys
sys.path.insert(0,"/work")
from analyze import canonical
ca=[canonical(p) for p in PA]
lookup={e.tobytes():(i,s) for i,(s,e) in enumerate(ca)}
matched=0
for p in PB:
    s,e=canonical(p)
    if e.tobytes() in lookup:
        matched+=1
print("third-layer B rows matching A after symbolic gate identification:",matched,"/256")
sens = np.abs(D["A_W4"].ravel()) @ np.abs(PA[:,528:1040])
allactive = (D["A_W4"] @ PA[:,528:1040]).ravel()

# Variables: x[16], epigraph h[212], and a nonnegative difference t.
base=hstack([csr_matrix(G1[:,:16]),-eye(n),csr_matrix((n,1))],format="csr")
base_rhs=-G1[:,-1]
bounds=[(-1,1)]*16+[(0,None)]*n+[(0,None)]
objective=np.r_[np.zeros(16+n),-1.0]
witnesses=[]
maxdiff=[]
for a,b in pairs:
    pA,pB=G2[a],G2[b]
    dd=pB-pA
    assert dd[-1]==0 and np.all(dd[:16]==0)
    d=dd[16:16+n]
    assert np.all(d>=0)
    changed=np.flatnonzero(d)
    assert len(changed)<=4
    assert np.all(pB[16:16+n]<=0)
    best=-np.inf
    bestx=None
    for bits in product([0,1],repeat=len(changed)):
        active=changed[np.array(bits,dtype=bool)]
        drow=d[active]@G1[active,:16] if len(active) else np.zeros(16)
        dc=float(d[active]@G1[active,-1]) if len(active) else 0.
        rows=[]
        rhs=[]
        # t <= p_B; epigraph minimization makes this condition exact.
        r=np.zeros(17+n)
        r[16:16+n]=-pB[16:16+n]
        r[-1]=1
        rows.append(r); rhs.append(pB[-1])
        # t <= p_B-p_A on this sign region.
        r=np.zeros(17+n); r[:16]=-drow; r[-1]=1
        rows.append(r); rhs.append(dc)
        for j,on in zip(changed,bits):
            r=np.zeros(17+n)
            r[:16]=(-1 if on else 1)*G1[j,:16]
            rows.append(r)
            rhs.append((1 if on else -1)*G1[j,-1])
        r=linprog(objective,A_ub=vstack([base,csr_matrix(np.array(rows))],format="csr"),
                  b_ub=np.r_[base_rhs,rhs],bounds=bounds,method="highs")
        if r.success and -r.fun>best:
            best=float(-r.fun)
            bestx=r.x[:16].copy()
    assert bestx is not None
    witnesses.append(bestx)
    maxdiff.append(best)
    print("pair",int(a),int(b),"max gate difference",best,
          "weight sensitivity",float(sens[a]),"product bound",float(best*sens[a]))
witnesses=np.array(witnesses)
maxdiff=np.array(maxdiff)
priority=maxdiff*sens[pairs[:,0]]
order=np.argsort(-priority)
np.savez("/work/gate_difference_lp.npz",points=witnesses,maxdiff=maxdiff,pairs=pairs,
         sensitivity=sens[pairs[:,0]],allactive=allactive[pairs[:,0]],order=order)
np.save("/work/difference_batch1.npy",witnesses[order[:8]])
print("first batch pairs:",pairs[order[:8]].tolist())
print("maximum individual difference:",maxdiff.max())

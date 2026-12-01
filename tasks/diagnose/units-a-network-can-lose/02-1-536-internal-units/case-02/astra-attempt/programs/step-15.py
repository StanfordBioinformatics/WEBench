# WHY: Turn the dead-unit LP bounds into rigorous rational upper certificates and assemble the fully excluded/removable set.
import numpy as np, scipy.optimize as so, scipy.sparse as sp, itertools, json
from fractions import Fraction as Fq
D=np.load("/work/source_weights.npz"); T=np.load("/work/relax_data.npz")
G=T["G"]; Q=T["Q"]; F=T["F"]; lo=D["lo"]; hi=D["hi"]
dead=[10,267,636,664]
certificates={}
def frac(v): return Fq.from_float(float(v))
for j in dead:
    pos=np.flatnonzero(Q[j]>0); neg=np.flatnonzero(Q[j]<0)
    AA=sp.hstack([sp.csr_matrix(G[neg,:12]),-sp.eye(len(neg))],format="csr")
    bb=-G[neg,-1]
    gu=T["gu"][neg]
    bounds=list(zip(lo,hi))+[(0,float(v)) for v in gu]
    branch_records=[]
    for bits in itertools.product([0,1],repeat=len(pos)):
        ff=F[j]+(Q[j,pos]*np.array(bits))@G[pos]
        c=np.r_[ff[:12],Q[j,neg]]
        r=so.linprog(-c,A_ub=AA,b_ub=bb,bounds=bounds,method="highs")
        assert r.success
        # Any nonnegative dyadic multipliers give a valid Lagrangian upper bound.
        scale=2**36
        li=np.maximum(0,np.rint(-r.ineqlin.marginals*scale)).astype(np.int64)
        lam=[Fq(int(v),scale) for v in li]
        residual=[frac(v) for v in c]
        ub=frac(ff[-1])
        for n,g in enumerate(neg):
            ub+=lam[n]*frac(bb[n])
            for d in range(12):
                residual[d]-=lam[n]*frac(G[g,d])
            residual[12+n]+=lam[n]
        lower=[frac(v) for v in lo]+[Fq(0)]*len(neg)
        upper=[frac(v) for v in hi]+[frac(v) for v in gu]
        ub+=sum(v*(upper[k] if v>=0 else lower[k]) for k,v in enumerate(residual))
        assert ub<0
        branch_records.append({"bits":list(bits),"upper_numerator":ub.numerator,
                               "upper_denominator":ub.denominator})
    best=max(Fq(c["upper_numerator"],c["upper_denominator"]) for c in branch_records)
    certificates[str(j)]={"branches":branch_records,"rigorous_upper":str(best)}
    print("row",j,"branches",len(branch_records),"rigorous global upper",float(best))
# Check the exact cancellation mechanism.
assert np.array_equal(D["W2"][289],D["W2"][390])
assert D["b2"][289]==D["b2"][390]
assert D["W3"][0,289]+D["W3"][0,390]==0
S=np.load("/work/exclusion_state.npz")
assert not S["first_single"].any()
assert not S["first_pair"].any()
assert not S["mixed_first"].any()
assert np.array_equal(np.flatnonzero(S["second_single"]),dead)
expected_pairs={(10,267),(10,636),(10,664),(267,636),(267,664),(636,664),(289,390)}
actual_pairs=set(map(tuple,np.transpose(np.nonzero(np.triu(S["second_pair"],1))).tolist()))
assert actual_pairs==expected_pairs
removable=np.zeros(1536,dtype=np.float64)
indices=np.array([768+j for j in dead+[289,390]])
removable[indices]=1.0
np.savez("/work/answer.npz",removable=removable)
with open("/work/dead_certificates.json","w") as f:
    json.dump(certificates,f)
print("removable hidden-unit IDs",np.flatnonzero(removable).tolist())
print("count",int(removable.sum()),"shape",removable.shape,"dtype",removable.dtype)

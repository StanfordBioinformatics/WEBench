# WHY: Bound affine gate logits over all valid abstract counter states.
# This is an invariant-domain MILP certificate, not network execution or fitting.
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint

A = np.load("/work/answer.npz")
D = np.load("/work/design_map.npz")
H = 45
results = []

def certify_counter(bits, pulse, modulus, inc_indices):
    bits = np.asarray(bits, dtype=int)
    powers = 2.0**np.arange(7)
    q = np.r_[powers,0.,0.]  # variables: seven bits, carry, increment
    base = np.zeros((2,9))
    base[0] = q
    base[0,7] = -modulus           # q >= modulus*carry
    base[1] = q
    base[1,7] = -1                 # q <= modulus-1+carry
    base_constraint = LinearConstraint(base, [0,-np.inf], [np.inf,modulus-1])

    def gate(row):
        w = A["W_hh"][row]
        assert np.all(A["W_ih"][row]==0)
        iw = w[inc_indices]
        assert np.all(iw==iw[0])
        relevant = set(bits.tolist()+[pulse]+list(inc_indices))
        assert all(w[j]==0 for j in range(H) if j not in relevant)
        return np.r_[w[bits], w[pulse], iw[0]], A["b_ih"][row]+A["b_hh"][row]

    def bound(label, row, sign, fixes, qlo=-np.inf, qhi=np.inf):
        w,b = gate(row)
        lo,hi = np.zeros(9),np.ones(9)
        for j,v in fixes.items():
            lo[j]=hi[j]=v
        constraints = [base_constraint,LinearConstraint(q[None,:],[qlo],[qhi])]
        # Minimize the signed logit; a margin >=64 proves exact saturation.
        res = milp(sign*w, integrality=np.ones(9), bounds=Bounds(lo,hi),
                   constraints=constraints, options={"mip_rel_gap":0.0})
        assert res.success, (label,res.message)
        margin = float(res.fun+sign*b)
        assert margin >= 64-1e-8, (label,margin)
        results.append((modulus,label,margin))

    for k,j in enumerate(bits):
        rz, rr = H+j, j
        if k==0:
            bound("low hold",rz,+1,{7:0,8:0})
            bound("low increment",rz,-1,{7:0,8:1})
            bound("low wrap",rz,-1,{7:1})
            bound("low set",rr,+1,{7:0,8:1,0:0})
            bound("low clear",rr,-1,{7:0,8:1,0:1})
            bound("low wrap clear",rr,-1,{7:1,8:0})
            bound("low wrap set",rr,+1,{7:1,8:1})
        else:
            bound(f"bit{k} idle",rz,+1,{7:0,8:0})
            for lower in range(k):
                bound(f"bit{k} hold lower{lower}",rz,+1,{7:0,8:1,lower:0})
            bound(f"bit{k} wrap update",rz,-1,{7:1})
            f={7:0,8:1}
            f.update({lower:1 for lower in range(k)})
            bound(f"bit{k} toggle",rz,-1,f)
            bound(f"bit{k} wrap clear",rr,-1,{7:1})
            bound(f"bit{k} set",rr,+1,{7:0,k:0})
            bound(f"bit{k} clear",rr,-1,{7:0,k:1})

    bound("carry set",pulse,+1,{7:0,8:1},modulus-1,modulus-1)
    bound("carry after wrap",pulse,-1,{7:1})
    bound("carry idle clear",pulse,-1,{7:0,8:0})
    bound("carry increment clear",pulse,-1,{7:0,8:1},qhi=modulus-2)

trans = D["trans"].astype(int).tolist()
S = np.load("/work/structure.npz")
inc1 = [trans.index(int(old)) for old in S["drive"]]
certify_counter(D["bits1"],int(D["p1"]),85,inc1)
certify_counter(D["bits2"],int(D["p2"]),109,[int(D["p1"])])
print("Certified regions:",len(results))
print("Minimum signed logit margin:",min(r[2] for r in results))
print("Both counter wrap cases certified over their full state domains.")
with open("/work/counter_certificate.txt","w") as f:
    for row in results:
        f.write(repr(row)+"\n")

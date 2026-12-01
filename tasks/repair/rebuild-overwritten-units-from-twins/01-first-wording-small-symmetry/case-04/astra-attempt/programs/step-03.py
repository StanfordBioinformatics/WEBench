# WHY: Complete missing weight orbits, prove sign-orientation uniqueness algebraically, and write a repair changing only the six isolated rows.
import numpy as np
import sympy as sp
from itertools import product
D=np.load("/work/given.npz")
B=np.load("/work/algebra.npz")
A=B["A"]; c=B["c"]; group=B["group"]
E=A*np.abs(c[:,None])
def orbit(a):
    return [np.r_[a[p],a[-1]] for p in group]
def key(a):
    vs=orbit(a)
    return min(tuple(v) for v in vs+[-v for v in vs])
classes={}
for u,e in enumerate(E):
    classes.setdefault(key(e),[]).append(u)
damaged=[]; holes=[]
for us in classes.values():
    expected={tuple(v) for v in orbit(E[us[0]])}
    actual={tuple(E[u]) for u in us}
    assert actual <= expected, ("orientation mismatch",us)
    assert len(set(np.sign(c[us])))==1
    absent=expected-actual
    if len(us)==1 and len(expected)==4:
        damaged.extend(us)
    elif absent:
        assert len(us)==3 and len(expected)==4 and len(absent)==1
        hole=np.array(next(iter(absent)))
        holes.append((us,int(np.sign(c[us[0]])),hole))
damaged.sort()
assert len(damaged)==len(holes)==int(D["num_damaged"][0])==6
print("Damaged indices:",damaged)
print("Missing orbit forms after absorbing |W2|:")
for j,(us,s,h) in enumerate(holes):
    print(j,"intact orbit units",us,"output sign",s,"missing form",h)
# Reversing a repaired affine form changes the network only by an affine term.
# Check whether any nonempty subset of such changes can be invariant.
cols=[]
for us,s,h in holes:
    residual=s*(h[:-1]-np.mean([v[:-1] for v in orbit(h)],axis=0))
    z=np.rint(64*residual).astype(np.int64)
    assert np.array_equal(z/64,residual)
    cols.append(z)
R=np.column_stack(cols)
rank=sp.Matrix(R.tolist()).rank()
invariant_flips=[bits for bits in product([0,1],repeat=6)
                 if np.all(R@np.array(bits,dtype=np.int64)==0)]
print("Exact rank of non-invariant affine corrections:",rank)
print("Invariant sign-flip subsets:",invariant_flips)
assert invariant_flips==[(0,0,0,0,0,0)]
repaired=A.copy(); unused=damaged.copy(); assignments=[]
for us,s,h in holes:
    u=next(u for u in unused if np.sign(c[u])==s)
    unused.remove(u)
    repaired[u]=h/abs(c[u])
    assert np.array_equal(abs(c[u])*repaired[u],h)
    assignments.append((u,us))
assert not unused
changed=np.flatnonzero(np.any(repaired!=A,axis=1)).tolist()
assert changed==damaged
print("Replacement slot -> intact units of completed orbit:",assignments)
print("Exactly changed rows:",changed)
np.savez("/work/answer.npz",W1=repaired[:,:18],b1=repaired[:,18])
np.savez("/work/repair_certificate.npz",damaged=np.array(damaged),
         missing_forms=np.array([h for _,_,h in holes]),
         signs=np.array([s for _,s,_ in holes]),orientation_residuals=R)

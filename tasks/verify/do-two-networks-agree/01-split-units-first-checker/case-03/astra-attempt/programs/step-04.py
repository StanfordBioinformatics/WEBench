# WHY: Independently verify exact algebraic identities using dyadic integer arithmetic, not network evaluations.
import numpy as np
from fractions import Fraction
from pathlib import Path

code = r'''
import numpy as np
from fractions import Fraction
D = np.load("/work/weights.npz")
C = np.load("/work/certificate.npz")
for n in ("A","B"):
    assert np.all(C[n+"_kind"] == 2)
    assert np.all((C[n+"_scale"] >= 1e-12) & (C[n+"_scale"] <= 1e12))
    g = C[n+"_group"]
    assert np.all((g == np.floor(g)) & (g >= 0) & (g < 512))

def common_den(arrays):
    return max(float(v).as_integer_ratio()[1] for a in arrays for v in a.flat)

def ints(a, den):
    assert max(abs(float(v)*den) for v in a.flat) < 2**53
    out = (a*den).astype(np.int64)
    assert np.array_equal(out.astype(np.float64)/den, a)
    return out

def expressions(l):
    names = ("A","B")
    wd = common_den([D[f"{n}_{t}{l}"] for n in names for t in ("W","b")])
    sd = 1 if l == 1 else common_den([C[n+"_scale"][l-2] for n in names])
    result = {}
    for n in names:
        wi = ints(D[f"{n}_W{l}"],wd)
        bi = ints(D[f"{n}_b{l}"],wd)
        if l == 1:
            p = np.column_stack([bi, wi])
        else:
            si = ints(C[n+"_scale"][l-2],sd)
            gi = C[n+"_group"][l-2].astype(int)
            h = np.zeros((256,512), dtype=np.int64)
            h[np.arange(256),gi] = si
            safety = 256*int(np.max(np.abs(wi)))*int(np.max(np.abs(si)))
            assert safety < 2**63
            assert int(np.max(np.abs(bi)))*sd < 2**63
            p = np.column_stack([bi*sd, wi @ h])
        result[n] = p
    return result, wd*sd

for l in (1,2,3):
    ps,den = expressions(l)
    representatives = {}
    count = 0
    for n in ("A","B"):
        for i,p in enumerate(ps[n]):
            s = Fraction.from_float(float(C[n+"_scale"][l-1,i]))
            m = int(np.max(np.abs(p)))
            assert s == Fraction(m,den), (n,l,i,"scale not exact")
            gcd = int(np.gcd.reduce(np.abs(p)))
            assert gcd > 0
            primitive = tuple(int(v) for v in p//gcd)
            k = int(C[n+"_group"][l-1,i])
            if k in representatives:
                assert primitive == representatives[k], (n,l,i,"group mismatch")
            else:
                representatives[k] = primitive
            count += 1
    print("Exact layer",l,":",count,"unit identities;",len(representatives),"shared groups")

ys,den = expressions(4)
assert np.array_equal(ys["A"],ys["B"])
print("Exact output coefficient equality verified; common denominator",den)
answer = {"verdict":np.array([1.],dtype=np.float64),
          "x":np.zeros(16,dtype=np.float64)}
for n in ("A","B"):
    for t in ("kind","group","scale"):
        answer[n.lower()+"_"+t] = C[n+"_"+t].astype(np.float64)
np.savez("/work/answer.npz", **answer)
print("Wrote /work/answer.npz with keys",sorted(answer))
'''
Path("/work/verify_exact.py").write_text(code)
exec(compile(code, "/work/verify_exact.py", "exec"))

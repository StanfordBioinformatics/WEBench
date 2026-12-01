# WHY: Save the algebraically reconstructed integer network and bound errors over [-4,4]^6 without evaluating any input.
import numpy as np
from fractions import Fraction
p=np.load("/work/collapse2.npz")
s=np.load("/work/source_weights.npz")
ans={
    "A1":p["K1"][:,:6].astype(np.float64),
    "a1":p["K1"][:,6].astype(np.float64),
    "A2":p["K2"][:,:6].astype(np.float64),
    "a2":p["K2"][:,6].astype(np.float64),
    "A3":np.rint(p["B3"][:,:6]).astype(np.float64),
    "a3":np.rint(p["B3"][:,6]).astype(np.float64),
}
assert all(np.all(v==np.rint(v)) and np.max(np.abs(v))<=127 for v in ans.values())
np.savez("/work/answer.npz",**ans)
for k,v in ans.items():
    print(k,":\n",v)

# Fractions represent the stored floats exactly. These are interval/radius
# calculations over the whole input box, not network evaluations.
def Q(a):
    a=np.asarray(a)
    return np.array([Fraction(float(v)) for v in a.flat],dtype=object).reshape(a.shape)
q={k:Q(v) for k,v in ans.items()}
w={k:Q(s[k]) for k in ("W1","b1","W2","b2","W3","b3","out_scale")}
C1,C2=Q(p["C1"]),Q(p["C2"])
D=w["out_scale"][:,None]
E1=w["W1"]-C1@q["A1"]
e1b=w["b1"]-C1@q["a1"]
E2=w["W2"]@C1-C2@q["A2"]
e2b=w["b2"]-C2@q["a2"]
E3=w["W3"]@C2-D*q["A3"]
e3b=w["b3"]-w["out_scale"]*q["a3"]
radius=np.array([Fraction(4)]*6,dtype=object)
H1=abs(q["A1"])@radius+abs(q["a1"])
H2=abs(q["A2"])@H1+abs(q["a2"])
d1=abs(E1)@radius+abs(e1b)
d2=abs(w["W2"])@d1+abs(E2)@H1+abs(e2b)
d3=abs(w["W3"])@d2+abs(E3)@H2+abs(e3b)
print("Uniform real-arithmetic discrepancy bounds:",[float(v) for v in d3])

# A deliberately conservative gamma_64 bound for each <=9-term affine sum.
gamma=Fraction(64,2**53-64)
f1=d1+gamma*(abs(w["W1"])@radius+abs(w["b1"]))
Hs1=C1@H1+f1
f2=abs(w["W2"])@f1+abs(E2)@H1+abs(e2b)
f2+=gamma*(abs(w["W2"])@Hs1+abs(w["b2"]))
Hs2=C2@H2+f2
f3=abs(w["W3"])@f2+abs(E3)@H2+abs(e3b)
f3+=gamma*(abs(w["W3"])@Hs2+abs(w["b3"]))
f3+=gamma*abs(w["out_scale"])*(abs(q["A3"])@H2+abs(q["a3"]))
print("Uniform bounds including conservative float64 roundoff:",[float(v) for v in f3])
assert all(v<Fraction(1,1000000) for v in f3)

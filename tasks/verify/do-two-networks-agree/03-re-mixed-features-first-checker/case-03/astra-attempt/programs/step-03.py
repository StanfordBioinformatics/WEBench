# WHY: Independently prove all certificate claims using exact dyadic/integer arithmetic, without network evaluation.
import numpy as np
from pathlib import Path

code = r'''
import numpy as np
from fractions import Fraction

W = np.load("/work/weights.npz")
C = np.load("/work/candidate_cert.npz")
nets = ("A","B")
counts = []
for l in range(3):
    used = [int(C[n.lower()+"_group"][l,i])
            for n in nets for i in range(256)
            if C[n.lower()+"_kind"][l,i] == 2]
    counts.append(max(used)+1)

def common_den(arrays):
    return max(float(v).as_integer_ratio()[1] for a in arrays for v in a.flat)

def integers(a,q):
    return np.array([float(v).as_integer_ratio()[0] *
                     (q//float(v).as_integer_ratio()[1])
                     for v in a.flat], dtype=object).reshape(a.shape)

def exact_bounds(p, lower, upper):
    pos, neg = np.maximum(p,0), np.minimum(p,0)
    return pos @ lower + neg @ upper, pos @ upper + neg @ lower

qH = 1
H = {n: np.concatenate([np.zeros((16,1),dtype=object),
                        np.eye(16,dtype=object)],axis=1) for n in nets}
lower = np.array([1]+[-1]*16,dtype=object)
upper = np.array([1]+[1]*16,dtype=object)
total_equalities = 0

for l in range(3):
    arrays = [W[f"{n}_{t}{l+1}"] for n in nets for t in ("W","b")]
    qW = common_den(arrays)
    qP = qH*qW
    width = len(upper)
    nextH, refs = {}, {}
    new_upper = [None]*counts[l]
    checks = {0:0,1:0,2:0}
    for n in nets:
        wi = integers(W[f"{n}_W{l+1}"],qW)
        bi = integers(W[f"{n}_b{l+1}"],qW)
        P = wi @ H[n]
        P[:,0] += bi*qH
        L,U = exact_bounds(P,lower,upper)
        out = np.zeros((256,width+counts[l]),dtype=object)
        for i in range(256):
            kind = int(C[n.lower()+"_kind"][l,i])
            checks[kind] += 1
            if kind == 0:
                assert U[i] <= 0, (n,l,i,"inactive bound",U[i],qP)
            elif kind == 1:
                assert L[i] >= 0, (n,l,i,"linear bound",L[i],qP)
                out[i,:width] = P[i]
            else:
                k = int(C[n.lower()+"_group"][l,i])
                sn,sd = float(C[n.lower()+"_scale"][l,i]).as_integer_ratio()
                assert (sn*qP) % sd == 0
                s_num = (sn*qP)//sd
                assert s_num > 0
                assert all(v % s_num == 0 for v in P[i]), (n,l,i,"nonintegral canonical expression")
                e = P[i] // s_num
                if k not in refs:
                    refs[k] = e.copy()
                    _,u = exact_bounds(e,lower,upper)
                    new_upper[k] = max(0,int(u))
                else:
                    assert np.array_equal(e,refs[k]), (n,l,i,"group disagreement")
                    total_equalities += 1
                out[i,width+k] = s_num
        nextH[n] = out
    assert len(refs) == counts[l] and all(u is not None for u in new_upper)
    H, qH = nextH, qP
    lower = np.concatenate([lower,np.zeros(counts[l],dtype=object)])
    upper = np.concatenate([upper,np.array(new_upper,dtype=object)])
    print("Exact layer",l+1,"passed:",checks,"shared groups",counts[l],
          "numerator denominator",qH)

qW = common_den([W[f"{n}_{t}4"] for n in nets for t in ("W","b")])
Y = {}
for n in nets:
    Y[n] = (integers(W[f"{n}_W4"],qW) @ H[n])[0]
    Y[n][0] += integers(W[f"{n}_b4"],qW)[0]*qH
assert np.array_equal(Y["A"],Y["B"]), "Exact output disagreement"
print("Exact group-expression equalities checked:",total_equalities)
print("Exact output equality: PASS; all",len(Y["A"]),"coefficients agree.")
answer = {k:C[k].astype(np.float64) for k in C.files}
assert set(answer)=={"verdict","x","a_kind","a_group","a_scale",
                     "b_kind","b_group","b_scale"}
np.savez("/work/answer.npz",**answer)
print("Wrote /work/answer.npz")
'''
Path("/work/exact_verify.py").write_text(code)
exec(compile(code, "/work/exact_verify.py", "exec"))

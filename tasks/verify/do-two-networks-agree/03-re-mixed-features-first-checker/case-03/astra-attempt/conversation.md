# Conversation: Prove two networks agree or show a difference (re-mixed features, first checker), case 03

| | |
|---|---|
| Task | [Prove two networks agree or show a difference](../../../README.md) |
| Result | **Passed** |
| How it counts | not scored, this version is not in the benchmark: older version, replaced by a corrected one |
| Rule check | followed the rules |
| Replies from Astra | 5 |
| Test runs used | 0 of 50 |
| Thinking time | 4 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver propagated affine expressions in x and the shared g-variables layer by layer: provably dead units became kind 0, provably always-active units became kind 1 and were replaced by their own pre-activation expression, and the rest became kind 2. Each kind-2 unit was grouped by exact positive proportionality, using a canonical integer key (dyadic numerators divided by their gcd) that also gave its scale. The two output expressions then matched coefficient for coefficient, so it submitted verdict E with this certificate after an exact integer re-check.

**Rule check (followed the rules):** The solver built and exactly verified the equivalence certificate by symbolic affine propagation and box bounds from the weights alone. It used no EXECUTE passes, no point evaluations and no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first inspect the weights and first-layer bounds, then try to construct the algebraic certificate without evaluating either network.

```python
# WHY: Inspect the supplied weights and compute exact box bounds for first-layer affine expressions.
import numpy as np
print("keys:", sorted(W.keys()))
for n in ("A", "B"):
    for l in range(1, 5):
        w, b = W[f"{n}_W{l}"], W[f"{n}_b{l}"]
        print(n, l, "shape", w.shape, "nonzero", np.count_nonzero(w),
              "weight range", (w.min(), w.max()), "bias range", (b.min(), b.max()))
    w, b = W[f"{n}_W1"], W[f"{n}_b1"]
    r = np.abs(w).sum(axis=1)
    print(n, "layer-1 inactive", np.sum(b+r <= 0),
          "linear", np.sum(b-r >= 0), "uncertain", np.sum((b+r > 0) & (b-r < 0)))
np.savez("/work/weights.npz", **{k: W[k] for k in W})
```

> **Reviewer note on this step (code): allowed.** Weight statistics and interval bounds of layer-1 pre-activations over the whole box; no input is evaluated.

**Test harness** (ran the program)

~~~~text
keys: ['A_W1', 'A_W2', 'A_W3', 'A_W4', 'A_b1', 'A_b2', 'A_b3', 'A_b4', 'B_W1', 'B_W2', 'B_W3', 'B_W4', 'B_b1', 'B_b2', 'B_b3', 'B_b4']
A 1 shape (256, 16) nonzero 3799 weight range (np.float64(-44.0), np.float64(36.0)) bias range (np.float64(-30.5), np.float64(361.0))
A 2 shape (256, 256) nonzero 55956 weight range (np.float64(-304.0), np.float64(216.0)) bias range (np.float64(-1866.125), np.float64(3169.5))
A 3 shape (256, 256) nonzero 52671 weight range (np.float64(-152.0), np.float64(128.0)) bias range (np.float64(-3509.75), np.float64(3708.5))
A 4 shape (1, 256) nonzero 227 weight range (np.float64(-624.0), np.float64(819.0)) bias range (np.float64(-94887.1875), np.float64(-94887.1875))
A layer-1 inactive 4 linear 16 uncertain 236
B 1 shape (256, 16) nonzero 3798 weight range (np.float64(-16.0), np.float64(22.0)) bias range (np.float64(-35.5), np.float64(144.0))
B 2 shape (256, 256) nonzero 56173 weight range (np.float64(-152.0), np.float64(400.0)) bias range (np.float64(-705.75), np.float64(674.75))
B 3 shape (256, 256) nonzero 53325 weight range (np.float64(-896.0), np.float64(528.0)) bias range (np.float64(-2049.625), np.float64(6796.5))
B 4 shape (1, 256) nonzero 232 weight range (np.float64(-702.0), np.float64(1092.0)) bias range (np.float64(-111531.859375), np.float64(-111531.859375))
B layer-1 inactive 7 linear 13 uncertain 236

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

Both networks contain units whose status can be proved directly from box bounds. I’ll propagate affine expressions, eliminate provably inactive units, and group positively proportional ReLUs across the networks.

```python
# WHY: Construct a candidate equivalence certificate using symbolic affine substitution and box bounds only.
import numpy as np, math
from functools import reduce
from pathlib import Path

code = r'''
import numpy as np, math
from functools import reduce

W = np.load("/work/weights.npz")
D = 1 + 16 + 3*512
lo, hi = np.zeros(D), np.zeros(D)
lo[0] = hi[0] = 1
lo[1:17], hi[1:17] = -1, 1
H = {}
cert = {}
for n in ("A", "B"):
    H[n] = np.zeros((16,D))
    H[n][:,1:17] = np.eye(16)
    for name in ("kind", "group"):
        cert[f"{n.lower()}_{name}"] = np.zeros((3,256), dtype=np.float64)
    cert[f"{n.lower()}_scale"] = np.ones((3,256), dtype=np.float64)

def bounds(p):
    return (np.maximum(p,0) @ lo + np.minimum(p,0) @ hi,
            np.maximum(p,0) @ hi + np.minimum(p,0) @ lo)

def canonical(p):
    inds = np.flatnonzero(p)
    rats = [float(p[i]).as_integer_ratio() for i in inds]
    den = max(q for a,q in rats)
    nums = [a*(den//q) for a,q in rats]
    g = reduce(math.gcd, nums)
    scale = g/den
    nums = [a//g for a in nums]
    key = tuple(zip(inds.tolist(), nums))
    return key, scale, p/scale

preacts, groupexpr = {}, {}
for l in range(3):
    table, exprs, nextH = {}, [], {}
    for n in ("A","B"):
        P = W[f"{n}_W{l+1}"] @ H[n]
        P[:,0] += W[f"{n}_b{l+1}"]
        preacts[f"{n}{l+1}"] = P.copy()
        L,U = bounds(P)
        out = np.zeros((256,D))
        for i,p in enumerate(P):
            if U[i] <= 0:
                kind = 0
            elif L[i] >= 0:
                kind = 1
                out[i] = p
            else:
                kind = 2
                key,s,e = canonical(p)
                if key not in table:
                    k = len(table)
                    table[key] = k
                    exprs.append(e)
                    _,upper = bounds(e)
                    hi[17+512*l+k] = max(0,upper)
                k = table[key]
                cert[f"{n.lower()}_group"][l,i] = k
                cert[f"{n.lower()}_scale"][l,i] = s
                out[i,17+512*l+k] = s
            cert[f"{n.lower()}_kind"][l,i] = kind
        nextH[n] = out
        print("layer", l+1, n,
              "kind counts", np.bincount(cert[f"{n.lower()}_kind"][l].astype(int),minlength=3),
              "cumulative groups",len(table))
    H = nextH
    groupexpr[f"layer{l+1}"] = np.array(exprs)
    print("scale range", min(cert[f"{n.lower()}_scale"][l].min() for n in ("A","B")),
          max(cert[f"{n.lower()}_scale"][l].max() for n in ("A","B")))
Y = {}
for n in ("A","B"):
    Y[n] = (W[f"{n}_W4"] @ H[n])[0]
    Y[n][0] += W[f"{n}_b4"][0]
diff = Y["A"]-Y["B"]
print("output largest coefficient A",np.max(np.abs(Y["A"])))
print("output residual max",np.max(np.abs(diff)),"nonzero coefficients",np.count_nonzero(diff))
print("residual entries",[(int(i),float(diff[i])) for i in np.flatnonzero(diff)][:80])
np.savez("/work/candidate_cert.npz", verdict=np.ones(1), x=np.zeros(16), **cert)
np.savez("/work/symbolic.npz", lo=lo, hi=hi, YA=Y["A"], YB=Y["B"],
         **preacts, **groupexpr)
'''
Path("/work/build_certificate.py").write_text(code)
exec(compile(code, "/work/build_certificate.py", "exec"))
```

> **Reviewer note on this step (code): allowed.** Symbolic affine propagation and interval bounds over the full box, computed from weights only; no network is run at a point.

**Test harness** (ran the program)

~~~~text
layer 1 A kind counts [  4  16 236] cumulative groups 187
layer 1 B kind counts [  7  13 236] cumulative groups 187
scale range 0.015625 1.0
layer 2 A kind counts [  5  14 237] cumulative groups 198
layer 2 B kind counts [  4  11 241] cumulative groups 198
scale range 0.000244140625 1.0
layer 3 A kind counts [  9  13 234] cumulative groups 187
layer 3 B kind counts [  4  15 237] cumulative groups 187
scale range 1.52587890625e-05 1.0
output largest coefficient A 1037.15625
output residual max 0.0 nonzero coefficients 0
residual entries []

[passes left 50 of 50; replies left 88 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 3: Astra

The symbolic construction matched all ReLU groups and produced identical output expressions. I’ll now verify every bound and equality independently with exact integer arithmetic, then write the answer file.

```python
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
```

> **Reviewer note on this step (code): allowed.** Exact rational re-check of the symbolic certificate over the whole box; no concrete input is evaluated and nothing is fitted.

**Test harness** (ran the program)

~~~~text
Exact layer 1 passed: {0: 11, 1: 29, 2: 472} shared groups 187 numerator denominator 64
Exact layer 2 passed: {0: 9, 1: 25, 2: 478} shared groups 198 numerator denominator 1048576
Exact layer 3 passed: {0: 13, 1: 28, 2: 471} shared groups 187 numerator denominator 4294967296
Exact group-expression equalities checked: 849
Exact output equality: PASS; all 589 coefficients agree.
Wrote /work/answer.npz

[passes left 50 of 50; replies left 87 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 4: Astra

Exact verification passed every bound, 849 shared-group equalities, and all 589 output coefficients. This proves Case E. I’ll check the submission format next.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 5: Astra

Case E: the networks are equal throughout the box. `exact_verify.py` verified every certificate claim and exact output equality. Format CHECK passed. No network evaluations were used; no uncertainties remain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~

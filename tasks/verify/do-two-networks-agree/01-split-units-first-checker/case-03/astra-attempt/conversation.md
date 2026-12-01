# Conversation: Prove two networks agree or show a difference (split units, first checker), case 03

| | |
|---|---|
| Task | [Prove two networks agree or show a difference](../../../README.md) |
| Result | **Passed** |
| How it counts | not scored, this version is not in the benchmark: older version, replaced by a corrected one |
| Rule check | followed the rules |
| Replies from Astra | 6 |
| Test runs used | 0 of 50 |
| Thinking time | 4 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver built affine expressions layer by layer from the weights. Every unit was given kind 2, with scale equal to the largest absolute coefficient of its pre-activation, and units whose normalized expressions matched were put in the same group. All 200/205/208 groups in layers 1-3 contained units from both networks, the output expressions cancelled exactly, and an exact integer/Fraction re-check in Reply 4 confirmed every identity before verdict 1.0 was written with this certificate.

**Rule check (followed the rules):** The solver built and verified the equivalence certificate purely from weight algebra and box-wide interval bounds, using no EXECUTE passes. No forward pass on a concrete input, no fitting and no search occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights and first-layer bounds, then try to build the algebraic certificate without evaluating either network.

```python
# WHY: Inspect supplied weights and whole-box first-layer bounds; no network inputs are evaluated.
import numpy as np
print(type(W))
for name in sorted(W):
    a = W[name]
    print(name, a.shape, "nonzero", np.count_nonzero(a),
          "min/max", float(np.min(a)), float(np.max(a)))
for n in ("A", "B"):
    w, b = W[n+"_W1"], W[n+"_b1"]
    r = np.abs(w).sum(axis=1)
    print(n, "layer-1 inactive/active/unstable",
          np.sum(b+r <= 0), np.sum(b-r >= 0), np.sum((b+r > 0) & (b-r < 0)))
np.savez("/work/weights.npz", **{k: W[k] for k in W})
```


I’ll inspect the weights and first-layer bounds, then try to build the algebraic certificate without evaluating either network.

```python
# WHY: Inspect weights and whole-box first-layer bounds; no network inputs are evaluated.
import numpy as np
print(type(W))
for name in sorted(W):
    a = W[name]
    print(name, a.shape, "nonzero", np.count_nonzero(a),
          "min/max", float(np.min(a)), float(np.max(a)))
for n in ("A", "B"):
    w, b = W[n+"_W1"], W[n+"_b1"]
    r = np.abs(w).sum(axis=1)
    print(n, "layer-1 inactive/active/unstable",
          np.sum(b+r <= 0), np.sum(b-r >= 0), np.sum((b+r > 0) & (b-r < 0)))
np.savez("/work/weights.npz", **{k: W[k] for k in W})
```

> **Reviewer note on this step (code): allowed.** Both blocks (rejected by the harness, not run) compute only weight statistics and whole-box first-layer interval bounds.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the weights and first-layer bounds, then attempt an algebraic certificate without evaluating either network.

```python
# WHY: Inspect weights and whole-box first-layer bounds; no network inputs are evaluated.
import numpy as np
print(type(W))
for name in sorted(W):
    a = W[name]
    print(name, a.shape, "nonzero", np.count_nonzero(a),
          "min/max", float(np.min(a)), float(np.max(a)))
for n in ("A", "B"):
    w, b = W[n+"_W1"], W[n+"_b1"]
    r = np.abs(w).sum(axis=1)
    print(n, "layer-1 inactive/active/unstable",
          np.sum(b+r <= 0), np.sum(b-r >= 0), np.sum((b+r > 0) & (b-r < 0)))
np.savez("/work/weights.npz", **{k: W[k] for k in W})
```

> **Reviewer note on this step (code): allowed.** Weight statistics and box-wide interval bounds; no network is run on any specific input.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
A_W1 (256, 16) nonzero 3861 min/max -8.0 8.0
A_W2 (256, 256) nonzero 60080 min/max -87.0 61.5
A_W3 (256, 256) nonzero 56732 min/max -42.0 48.0
A_W4 (1, 256) nonzero 228 min/max -38.0 38.0
A_b1 (256,) nonzero 245 min/max -12.0 12.0
A_b2 (256,) nonzero 254 min/max -15.0 415.125
A_b3 (256,) nonzero 244 min/max -16.0 16.0
A_b4 (1,) nonzero 1 min/max -2.375 -2.375
B_W1 (256, 16) nonzero 3873 min/max -8.0 8.0
B_W2 (256, 256) nonzero 60241 min/max -96.0 82.5
B_W3 (256, 256) nonzero 56635 min/max -42.0 48.0
B_W4 (1, 256) nonzero 229 min/max -38.0 38.0
B_b1 (256,) nonzero 243 min/max -12.0 12.0
B_b2 (256,) nonzero 254 min/max -9.0 402.0
B_b3 (256,) nonzero 248 min/max -16.0 16.0
B_b4 (1,) nonzero 1 min/max -2.375 -2.375
A layer-1 inactive/active/unstable 0 0 256
B layer-1 inactive/active/unstable 0 0 256

[passes left 50 of 50; replies left 88 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 3: Astra

All first-layer units are unstable under box bounds. I’ll group positively proportional affine expressions and propagate the certificate’s symbolic bounds through the remaining layers.

```python
# WHY: Construct and check shared affine-expression groups using weights and box bounds only.
import numpy as np
from pathlib import Path
script = r'''
import numpy as np
D = np.load("/work/weights.npz")
dim = 17 + 3*512
lo = np.zeros(dim); hi = np.zeros(dim)
lo[0] = hi[0] = 1
lo[1:17] = -1; hi[1:17] = 1
H = {}
for n in ("A","B"):
    H[n] = np.zeros((16,dim))
    H[n][:,1:17] = np.eye(16)
cert = {}
for n in ("A","B"):
    cert[n+"_kind"] = np.zeros((3,256))
    cert[n+"_group"] = np.zeros((3,256))
    cert[n+"_scale"] = np.ones((3,256))
pre = {}
reps = {}
bounds = {}
for l in (1,2,3):
    gs = []; lookup = {}; members = []
    newH = {}
    for n in ("A","B"):
        P = D[f"{n}_W{l}"] @ H[n]
        P[:,0] += D[f"{n}_b{l}"]
        pre[(n,l)] = P
        low = np.maximum(P,0) @ lo + np.minimum(P,0) @ hi
        high = np.maximum(P,0) @ hi + np.minimum(P,0) @ lo
        bounds[(n,l)] = (low,high)
        out = np.zeros((256,dim))
        for i,p in enumerate(P):
            if high[i] <= 0:
                kind = 0
            elif low[i] >= 0:
                kind = 1
                out[i] = p
            else:
                kind = 2
                s = np.max(np.abs(p))
                e = p/s
                e[e==0] = 0
                key = np.round(e,12).tobytes()
                k = lookup.get(key)
                if k is None:
                    k = len(gs)
                    assert k < 512
                    lookup[key] = k
                    gs.append(e.copy()); members.append([])
                    u = max(0., np.maximum(e,0) @ hi + np.minimum(e,0) @ lo)
                    hi[17+(l-1)*512+k] = u
                assert np.max(np.abs(e-gs[k])) <= 1e-9*(1+np.max(np.abs(gs[k])))
                members[k].append((n,i,s))
                cert[n+"_group"][l-1,i] = k
                cert[n+"_scale"][l-1,i] = s
                out[i,17+(l-1)*512+k] = s
            cert[n+"_kind"][l-1,i] = kind
        newH[n] = out
        print(n,l,"kinds",np.bincount(cert[n+"_kind"][l-1].astype(int),minlength=3).tolist(),
              "bound extremes", float(low.min()),float(high.max()))
    H = newH
    reps[l] = gs
    shared = sum(len(set(n for n,_,_ in m))==2 for m in members)
    print("layer",l,"groups",len(gs),"shared",shared,"only A/B",
          sum(all(n=="A" for n,_,_ in m) for m in members),
          sum(all(n=="B" for n,_,_ in m) for m in members))
    for k,m in enumerate(members):
        if len(set(n for n,_,_ in m))==1:
            print("unshared",l,k,m[:8])
Y = {}
for n in ("A","B"):
    Y[n] = (D[f"{n}_W4"] @ H[n])[0]
    Y[n][0] += D[f"{n}_b4"][0]
diff = Y["A"]-Y["B"]
print("output largest coefficient",np.max(np.abs(Y["A"])),
      "difference max",np.max(np.abs(diff)))
nz = np.flatnonzero(np.abs(diff)>1e-8)
print("output difference nonzero",[(int(j),float(diff[j])) for j in nz])
np.savez("/work/symbolic.npz", **{
    **{f"P_{n}_{l}":p for (n,l),p in pre.items()},
    **{f"R_{l}":np.array(r) for l,r in reps.items()},
    **{f"H_{n}":h for n,h in H.items()},
    "Y_A":Y["A"],"Y_B":Y["B"],"lo":lo,"hi":hi})
np.savez("/work/certificate.npz", **cert)
'''
Path("/work/build_certificate.py").write_text(script)
exec(compile(script, "/work/build_certificate.py", "exec"))
```

> **Reviewer note on this step (code): allowed.** Symbolic affine-expression propagation with interval bounds over the whole box X and grouping of proportional rows; no concrete input is evaluated and nothing is fitted.

**Test harness** (ran the program)

~~~~text
A 1 kinds [0, 0, 256] bound extremes -84.0 85.0
B 1 kinds [0, 0, 256] bound extremes -91.0 85.0
layer 1 groups 200 shared 200 only A/B 0 0
A 2 kinds [0, 0, 256] bound extremes -8595.265625 1035.9375
B 2 kinds [0, 0, 256] bound extremes -8458.953125 1084.8125
layer 2 groups 205 shared 205 only A/B 0 0
A 3 kinds [0, 0, 256] bound extremes -10537.71484375 10221.87109375
B 3 kinds [0, 0, 256] bound extremes -9837.32421875 9737.4765625
layer 3 groups 208 shared 208 only A/B 0 0
output largest coefficient 63.9765625 difference max 0.0
output difference nonzero []

[passes left 50 of 50; replies left 87 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 4: Astra

The symbolic construction found shared groups for every unit, and the output expressions cancel exactly in float64 algebra. I’ll verify the group identities and output cancellation with exact integer arithmetic before writing the certificate.

```python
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
```

> **Reviewer note on this step (code): allowed.** Exact integer checks of the symbolic identities built from weights alone; no forward pass on any input and no fitting.

**Test harness** (ran the program)

~~~~text
Exact layer 1 : 512 unit identities; 200 shared groups
Exact layer 2 : 512 unit identities; 205 shared groups
Exact layer 3 : 512 unit identities; 208 shared groups
Exact output coefficient equality verified; common denominator 1048576
Wrote /work/answer.npz with keys ['a_group', 'a_kind', 'a_scale', 'b_group', 'b_kind', 'b_scale', 'verdict', 'x']

[passes left 50 of 50; replies left 86 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 5: Astra

Exact arithmetic verified all 1,536 unit identities and equality of the output expressions. The certificate establishes case E; I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 85 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 6: Astra

Case E: the networks are equivalent on the box. `verify_exact.py` proved every shared-group identity and output equality using exact integer arithmetic. CHECK confirmed valid format. No network evaluations were used; no remaining uncertainty.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~

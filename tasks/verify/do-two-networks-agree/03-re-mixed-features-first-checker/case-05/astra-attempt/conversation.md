# Conversation: Prove two networks agree or show a difference (re-mixed features, first checker), case 05

| | |
|---|---|
| Task | [Prove two networks agree or show a difference](../../../README.md) |
| Result | **Passed** |
| How it counts | not scored, this version is not in the benchmark: older version, replaced by a corrected one |
| Rule check | followed the rules |
| Replies from Astra | 5 |
| Test runs used | 0 of 50 |
| Thinking time | 5 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** It computed whole-box interval bounds on every unit's affine pre-activation expression, layer by layer. Units with fixed sign became kind 0, or kind 1 with the unit replaced by its own affine expression. Every other unit was scaled to a canonical form (gcd of its dyadic integer numerators, power-of-two shift) and hashed into a group shared across A and B; the solver then confirmed that the two output expressions were identical (difference 0) and submitted verdict E with that certificate.

**Rule check (followed the rules):** The solver built and verified an algebraic certificate from weights and whole-box interval bounds only. No network was evaluated at a specific input, nothing was fitted, and no EXECUTE passes were used.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first inspect the weights, then try to construct the layer-by-layer algebraic certificate. This does not require evaluating either network at an input.

```python
# WHY: Inspect the supplied weight arrays and their structure without evaluating a network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()),
          "nonzero", np.count_nonzero(a), "unique", len(np.unique(a)))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/weights_copy.npz", **{k: np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** Only inspects weight statistics and saves a copy; no input is evaluated.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['A_W1', 'A_b1', 'A_W2', 'A_b2', 'A_W3', 'A_b3', 'A_W4', 'A_b4', 'B_W1', 'B_b1', 'B_W2', 'B_b2', 'B_W3', 'B_b3', 'B_W4', 'B_b4']
A_W1 (256, 16) range (np.float64(-11.0), np.float64(8.0)) nonzero 3783 unique 72
A_b1 (256,) range (np.float64(-69.0), np.float64(84.0)) nonzero 253 unique 103
A_W2 (256, 256) range (np.float64(-768.0), np.float64(512.0)) nonzero 55363 unique 1590
A_b2 (256,) range (np.float64(-3432.25), np.float64(2262.6875)) nonzero 256 unique 256
A_W3 (256, 256) range (np.float64(-88.0), np.float64(168.0)) nonzero 52289 unique 375
A_b3 (256,) range (np.float64(-3032.25), np.float64(4381.125)) nonzero 256 unique 256
A_W4 (1, 256) range (np.float64(-17.0), np.float64(36.25)) nonzero 216 unique 77
A_b4 (1,) range (np.float64(-109.3125), np.float64(-109.3125)) nonzero 1 unique 1
B_W1 (256, 16) range (np.float64(-8.0), np.float64(8.0)) nonzero 3823 unique 70
B_b1 (256,) range (np.float64(-81.0), np.float64(47.0)) nonzero 252 unique 99
B_W2 (256, 256) range (np.float64(-90.0), np.float64(48.0)) nonzero 55280 unique 1547
B_b2 (256,) range (np.float64(-311.5), np.float64(762.0)) nonzero 256 unique 254
B_W3 (256, 256) range (np.float64(-520.0), np.float64(656.0)) nonzero 52682 unique 383
B_b3 (256,) range (np.float64(-8285.53125), np.float64(8730.25)) nonzero 256 unique 256
B_W4 (1, 256) range (np.float64(-15.9375), np.float64(17.0)) nonzero 221 unique 87
B_b4 (1,) range (np.float64(-3645.828125), np.float64(-3645.828125)) nonzero 1 unique 1

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

I’ll eliminate units whose sign is fixed by box bounds and group the remaining units by proportional pre-activation expressions shared across A and B.

```python
# WHY: Construct a certificate using affine-expression substitution and interval
# bounds over the entire box; no network is evaluated at a specific input.
import numpy as np
import math
from pathlib import Path

code = r'''
import numpy as np
import math

def canonical(e):
    nz = np.flatnonzero(e)
    if not len(nz):
        return e.copy(), 1.0
    ratios = [float(e[j]).as_integer_ratio() for j in nz]
    den = max(d for n, d in ratios)
    ints = [n * (den // d) for n, d in ratios]
    gcd = math.gcd(*ints)
    pm = max(abs(n // gcd) for n in ints)
    shift = (pm - 1).bit_length()
    scale = (gcd / den) * (2.0 ** shift)
    norm = e / scale
    return norm, scale

def build(W):
    dim = 16 + 3*512 + 1
    ups = np.zeros(dim-1)
    ups[:16] = 1.
    kinds = {n: np.zeros((3,256)) for n in "AB"}
    groups = {n: np.zeros((3,256)) for n in "AB"}
    scales = {n: np.ones((3,256)) for n in "AB"}
    H = {}
    inputs = np.zeros((16,dim))
    inputs[:16,:16] = np.eye(16)
    H["A"] = inputs.copy()
    H["B"] = inputs.copy()
    pre_all, out_all, reps_all, bounds_all = [], [], [], []
    for layer in range(1,4):
        lookup, reps = {}, []
        newH, allpre, bs = {}, {}, {}
        for n in "AB":
            P = W[f"{n}_W{layer}"] @ H[n]
            P[:,-1] += W[f"{n}_b{layer}"]
            lower = P[:,-1] - np.abs(P[:,:16]).sum(axis=1) + np.minimum(P[:,16:-1],0) @ ups[16:]
            upper = P[:,-1] + np.abs(P[:,:16]).sum(axis=1) + np.maximum(P[:,16:-1],0) @ ups[16:]
            O = np.zeros_like(P)
            for i, e in enumerate(P):
                if upper[i] <= 0:
                    kinds[n][layer-1,i] = 0
                elif lower[i] >= 0:
                    kinds[n][layer-1,i] = 1
                    O[i] = e
                else:
                    norm, scale = canonical(e)
                    nz = np.flatnonzero(norm)
                    key = tuple(zip(nz.tolist(), norm[nz].tolist()))
                    if key not in lookup:
                        k = len(reps)
                        if k >= 512:
                            raise RuntimeError("Too many groups")
                        lookup[key] = k
                        reps.append(norm.copy())
                        u = norm[-1] + np.abs(norm[:16]).sum() + np.maximum(norm[16:-1],0) @ ups[16:]
                        ups[16 + 512*(layer-1) + k] = max(0.,u)
                    k = lookup[key]
                    kinds[n][layer-1,i] = 2
                    groups[n][layer-1,i] = k
                    scales[n][layer-1,i] = scale
                    O[i,16+512*(layer-1)+k] = scale
            newH[n], allpre[n], bs[n] = O, P, np.stack([lower,upper])
        H = newH
        pre_all.append(allpre)
        out_all.append(newH)
        reps_all.append(np.array(reps))
        bounds_all.append(bs)
        print("layer",layer,"groups",len(reps))
        for n in "AB":
            print(n, "kinds",np.bincount(kinds[n][layer-1].astype(int),minlength=3),
                  "scales",scales[n][layer-1].min(),scales[n][layer-1].max())
        ga = set(groups["A"][layer-1][kinds["A"][layer-1]==2].astype(int))
        gb = set(groups["B"][layer-1][kinds["B"][layer-1]==2].astype(int))
        print("shared",len(ga & gb),"A-only",sorted(ga-gb),"B-only",sorted(gb-ga))
    ys = {}
    for n in "AB":
        ys[n] = (W[f"{n}_W4"] @ H[n])[0]
        ys[n][-1] += W[f"{n}_b4"][0]
    diff = ys["A"]-ys["B"]
    tol = 1e-9*(1+np.abs(ys["A"]).max())
    print("output expression max difference",np.abs(diff).max(),"tolerance",tol,
          "nonzero differences",np.count_nonzero(diff))
    print("difference terms",[(int(j),float(diff[j])) for j in np.flatnonzero(diff)])
    cert = dict(verdict=np.array([float(np.abs(diff).max()<=tol)]),x=np.zeros(16))
    for n in "AB":
        cert[n.lower()+"_kind"] = kinds[n]
        cert[n.lower()+"_group"] = groups[n]
        cert[n.lower()+"_scale"] = scales[n]
    return cert, dict(pre=pre_all,out=out_all,reps=reps_all,bounds=bounds_all,
                      upper=ups,ys=ys)
'''
Path("/work/certificate_builder.py").write_text(code)
exec(code)
with np.load("/work/weights_copy.npz") as z:
    Wd = dict(z)
cert, details = build(Wd)
np.savez("/work/certificate_candidate.npz", **cert)
import pickle
with open("/work/algebra_details.pkl","wb") as f:
    pickle.dump(details,f)
```

> **Reviewer note on this step (code): allowed.** Builds symbolic affine expressions from weights and interval bounds over the whole box; no concrete input and no fitting.

**Test harness** (ran the program)

~~~~text
layer 1 groups 188
A kinds [ 10  14 232] scales 0.125 16.0
B kinds [  9   7 240] scales 0.125 16.0
shared 188 A-only [] B-only []
layer 2 groups 188
A kinds [  7  14 235] scales 0.125 512.0
B kinds [  6  12 238] scales 0.125 512.0
shared 188 A-only [] B-only []
layer 3 groups 190
A kinds [ 10  13 233] scales 1.0 128.0
B kinds [  5  15 236] scales 1.0 128.0
shared 190 A-only [] B-only []
output expression max difference 0.0 tolerance 6.900000000000001e-08 nonzero differences 0
difference terms []

[passes left 50 of 50; replies left 88 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 3: Astra

The construction found shared groups in all three layers, and the two output expressions match exactly in float64 algebra. I’ll independently verify the certificate with exact rational arithmetic before saving it.

```python
# WHY: Independently verify every certificate claim with exact rational affine
# algebra and whole-box bounds, then save the verified answer. No input is evaluated.
import numpy as np
import math
from fractions import Fraction
from pathlib import Path

source = r'''
import numpy as np
import math
from fractions import Fraction

def dyadic_array(a):
    a = np.asarray(a)
    rr = [float(v).as_integer_ratio() for v in a.flat]
    den = max(d for n,d in rr)
    ints = np.array([n*(den//d) for n,d in rr], dtype=object).reshape(a.shape)
    return ints, den

def exact_product(a, b):
    m = max((abs(int(v)) for v in a.flat), default=0)
    n = max((abs(int(v)) for v in b.flat), default=0)
    if m*n*a.shape[1] < 2**63:
        return (a.astype(np.int64) @ b.astype(np.int64)).astype(object)
    return a @ b

def affine(W, b, H, hd):
    wi, wd = dyadic_array(W)
    bi, bd = dyadic_array(b)
    p = exact_product(wi,H)
    pd = wd*hd
    den = math.lcm(pd,bd)
    p *= den//pd
    p[:,-1] += bi*(den//bd)
    return p, den

def interval(row, den, bounds):
    lo = hi = Fraction(int(row[-1]),den)
    for a,(l,u) in zip(row[:-1], bounds):
        a = int(a)
        if a > 0:
            lo += a*l/den
            hi += a*u/den
        elif a < 0:
            lo += a*u/den
            hi += a*l/den
    return lo, hi

def verify(W, c):
    assert set(c) == {"verdict","x","a_kind","a_group","a_scale",
                     "b_kind","b_group","b_scale"}
    assert c["verdict"].shape == (1,) and c["verdict"][0] == 1.
    assert c["x"].shape == (16,) and np.all(np.abs(c["x"])<=1)
    for k,v in c.items():
        assert v.dtype == np.float64 and np.isfinite(v).all()
    for n in "ab":
        for suffix in ["kind","group","scale"]:
            assert c[n+"_"+suffix].shape == (3,256)
        k,g,s = (c[n+"_"+t] for t in ["kind","group","scale"])
        assert np.isin(k,[0.,1.,2.]).all()
        assert np.equal(g,np.floor(g)).all() and (g>=0).all() and (g<=511).all()
        assert (s>=1e-12).all() and (s<=1e12).all()
    nv = 16
    bounds = [(Fraction(-1),Fraction(1)) for _ in range(nv)]
    h0 = np.zeros((16,17), dtype=object)
    h0[:,:16] = np.eye(16,dtype=int)
    H = {n:(h0.copy(),1) for n in "AB"}
    matches = 0
    total_stable = 0
    for layer in range(1,4):
        ids = sorted(set(
            int(c[n.lower()+"_group"][layer-1,i])
            for n in "AB" for i in range(256)
            if c[n.lower()+"_kind"][layer-1,i] == 2
        ))
        positions = {k:nv+j for j,k in enumerate(ids)}
        reps = {}
        new_bounds = {}
        new_H = {}
        margins = []
        for n in "AB":
            p,pd = affine(W[n+"_W"+str(layer)],W[n+"_b"+str(layer)],*H[n])
            kd = c[n.lower()+"_kind"][layer-1]
            gp = c[n.lower()+"_group"][layer-1]
            sc = c[n.lower()+"_scale"][layer-1]
            ns = nv+len(ids)
            sd = max(float(s).as_integer_ratio()[1] for s in sc)
            hd = math.lcm(pd,sd)
            hh = np.zeros((256,ns+1),dtype=object)
            for i in range(256):
                kind = int(kd[i])
                lo,hi = interval(p[i],pd,bounds)
                if kind == 0:
                    assert hi <= 0, (n,layer,i,"inactive",hi)
                    margins.append(-hi)
                    total_stable += 1
                elif kind == 1:
                    assert lo >= 0, (n,layer,i,"active",lo)
                    hh[i,:nv] = p[i,:nv]*(hd//pd)
                    hh[i,-1] = p[i,-1]*(hd//pd)
                    margins.append(lo)
                    total_stable += 1
                else:
                    k = int(gp[i])
                    sn,sd = float(sc[i]).as_integer_ratio()
                    rr,rd = p[i]*sd,pd*sn
                    if k in reps:
                        r0,d0 = reps[k]
                        assert np.equal(rr*d0,r0*rd).all(), (n,layer,i,k,"group mismatch")
                        matches += 1
                    else:
                        reps[k] = rr,rd
                        _,ub = interval(rr,rd,bounds)
                        new_bounds[k] = (Fraction(0),max(Fraction(0),ub))
                    hh[i,positions[k]] = sn*(hd//sd)
            new_H[n] = hh,hd
        assert set(reps) == set(ids)
        bounds += [new_bounds[k] for k in ids]
        nv += len(ids)
        H = new_H
        print("Exact layer",layer,":",len(ids),"groups;",
              "minimum stable-unit margin",min(margins))
    ya, da = affine(W["A_W4"],W["A_b4"],*H["A"])
    yb, db = affine(W["B_W4"],W["B_b4"],*H["B"])
    assert np.equal(ya*db,yb*da).all(), "output expressions differ"
    print("PASS: all",total_stable,"stable-unit claims,",matches,
          "non-first group memberships, and output equality are exact.")
    print("Final output expression has",np.count_nonzero(ya),"nonzero terms.")
'''
Path("/work/verify_exact.py").write_text(source)
exec(source)
with np.load("/work/weights_copy.npz") as z:
    wd = dict(z)
with np.load("/work/certificate_candidate.npz") as z:
    cert = dict(z)
verify(wd,cert)
np.savez("/work/answer.npz", **cert)
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** Exact rational re-check of the certificate algebra over the whole box; no forward pass on any specific input.

**Test harness** (ran the program)

~~~~text
Exact layer 1 : 188 groups; minimum stable-unit margin 1/64
Exact layer 2 : 188 groups; minimum stable-unit margin 1/64
Exact layer 3 : 190 groups; minimum stable-unit margin 39/2048
PASS: all 122 stable-unit claims, 848 non-first group memberships, and output equality are exact.
Final output expression has 258 nonzero terms.
Saved /work/answer.npz

[passes left 50 of 50; replies left 87 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 4: Astra

Exact rational verification passed: all 122 fixed-sign claims, 848 shared-group matches, and the final output equality hold. The certificate is saved; I’ll now check its file format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 5: Astra

Case E: the networks are equal throughout the box. `verify_exact.py` verified every certificate claim and output equality using exact rational arithmetic. CHECK confirmed the format. No EXECUTE passes were used; no uncertainties remain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~

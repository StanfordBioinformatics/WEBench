# Conversation: Prove two networks agree or show a difference (idle units added, exact checker), case 03

| | |
|---|---|
| Task | [Prove two networks agree or show a difference](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 14 |
| Test runs used | 3 of 50 |
| Thinking time | 13 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver used exact integer-scaled interval bounds over the box to mark units dead (kind 0) or always active (kind 1, substituted affinely), and grouped the remaining units by proportional exact expressions. All layer-1 groups matched, but layer 2 had 90 A/B unit pairs whose coefficients on layer-1 groups differed by sparse non-negative residuals. For each pair it split on the few affected layer-1 gates and solved LPs maximizing relu(z_B) - relu(z_A) over the box; it then ran the 8 best LP witnesses through EXECUTE, found a gap of 2.23 at the top witness, and bounded float roundoff from weight norms (exact-gap lower bound 1.91) before submitting that point as case D.

**Rule check (followed the rules):** All code was symbolic or LP analysis over the full box, or weight-only analysis; outputs at points came only from EXECUTE. The counterexample is an LP witness confirmed by EXECUTE, with a norm-based roundoff bound.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights, then try the exact symbolic certificate check. This does not evaluate either network at an input.

```python
# WHY: Inspect the supplied weight arrays and their numerical structure without evaluating a network.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
print("work files:", os.listdir("/work"))
for name in W:
    a = W[name]
    vals = np.unique(a)
    print(name, a.shape, "range", (float(a.min()), float(a.max())),
          "nonzero", int(np.count_nonzero(a)), "unique", len(vals),
          "sample values", vals[:12])
```

> **Reviewer note on this step (code): allowed.** Only reads and summarizes the weight arrays.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
keys: ['A_W1', 'A_b1', 'A_W2', 'A_b2', 'A_W3', 'A_b3', 'A_W4', 'A_b4', 'B_W1', 'B_b1', 'B_W2', 'B_b2', 'B_W3', 'B_b3', 'B_W4', 'B_b4']
work files: ['_public.npz', '_block.py']
A_W1 (256, 16) range (-8.0, 8.0) nonzero 3803 unique 65 sample values [-8.   -7.   -6.   -5.   -4.   -3.5  -3.   -2.5  -2.   -1.75 -1.5  -1.25]
A_b1 (256,) range (-40.0, 88.0) nonzero 254 unique 101 sample values [-40.   -18.5  -12.   -11.   -10.    -9.75  -9.25  -9.    -7.    -6.
  -5.    -4.5 ]
A_W2 (256, 256) range (-90.0, 48.0) nonzero 55056 unique 1425 sample values [-90.   -88.5  -87.   -85.5  -80.   -79.5  -76.25 -75.   -73.75 -73.5
 -72.5  -72.  ]
A_b2 (256,) range (-93.75, 421.09375) nonzero 256 unique 255 sample values [-93.75      -72.84375   -67.34375   -61.515625  -36.40625   -30.734375
 -30.296875  -28.625     -27.390625  -23.328125  -16.8984375 -16.7109375]
A_W3 (256, 256) range (-48.0, 48.0) nonzero 51482 unique 211 sample values [-48. -42. -36. -28. -24. -21. -20. -18. -16. -15. -14. -12.]
A_b3 (256,) range (-491.625, 1170.75) nonzero 256 unique 253 sample values [-491.625  -253.875  -222.25   -213.75   -209.     -191.75   -188.75
 -183.625  -154.1875 -154.125  -138.375  -125.375 ]
A_W4 (1, 256) range (-94.0625, 86.0) nonzero 224 unique 90 sample values [-94.0625 -86.     -75.25   -67.1875 -64.5    -53.75   -43.     -40.3125
 -37.625  -32.25   -26.875  -24.1875]
A_b4 (1,) range (595.89453125, 595.89453125) nonzero 1 unique 1 sample values [595.89453125]
B_W1 (256, 16) range (-8.0, 8.0) nonzero 3802 unique 65 sample values [-8.   -7.   -6.   -5.   -4.   -3.5  -3.   -2.5  -2.   -1.75 -1.5  -1.25]
B_b1 (256,) range (-76.0, 60.0) nonzero 254 unique 104 sample values [-76.  -73.  -63.  -38.5 -33.5 -12.  -11.  -10.   -9.   -8.   -7.   -6. ]
B_W2 (256, 256) range (-102.0, 56.0) nonzero 54896 unique 1435 sample values [-102.    -96.    -94.5   -90.    -87.    -84.    -82.    -80.    -78.
  -77.5   -75.    -73.75]
B_b2 (256,) range (-401.0, 399.4375) nonzero 256 unique 251 sample values [-401.         -97.65625    -67.1875     -47.140625   -33.625
  -31.4375     -31.4296875  -30.90625    -29.640625   -25.59375
  -23.359375   -20.3984375]
B_W3 (256, 256) range (-32.0, 48.0) nonzero 53385 unique 241 sample values [-32.  -30.  -28.  -24.  -20.  -18.  -16.  -15.  -13.  -12.  -11.  -10.5]
B_b3 (256,) range (-1801.875, 1110.4375) nonzero 256 unique 255 sample values [-1801.875     -466.25      -355.        -333.75      -269.
  -262.5625    -207.15625   -206.125     -159.5       -153.609375
  -151.625     -147.796875]
B_W4 (1, 256) range (-86.0, 86.0) nonzero 232 unique 90 sample values [-86.      -75.25    -64.5     -53.75    -43.      -40.3125  -32.25
 -28.21875 -26.875   -24.1875  -21.5     -16.125  ]
B_b4 (1,) range (586.8359375, 586.8359375) nonzero 1 unique 1 sample values [586.8359375]

[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll assign zero and always-active units using exact box bounds, and group proportional symbolic expressions across the networks. If the resulting output expressions match, this gives the required certificate.

```python
# WHY: Construct an exact, layer-by-layer algebraic certificate using integer
# coefficients for dyadic affine expressions; no network is evaluated at a point.
import numpy as np, math, pickle, time
from fractions import Fraction
np.savez("/work/weights.npz", **W)
script = r'''
import numpy as np, math, pickle, time
from fractions import Fraction

def integer_arrays(arrays):
    q = max(float(v).as_integer_ratio()[1].bit_length()-1
            for a in arrays for v in a.flat)
    den = 1 << q
    out = []
    for a in arrays:
        out.append(np.array([int(Fraction(float(v))*den) for v in a.flat],
                            dtype=object).reshape(a.shape))
    return out, den

def build(W):
    t = time.time()
    cert = {}
    for n in "AB":
        cert[n+"_kind"] = np.zeros((3,256), dtype=np.float64)
        cert[n+"_group"] = np.zeros((3,256), dtype=np.float64)
        cert[n+"_scale"] = np.ones((3,256), dtype=np.float64)
    labels = [("const",)] + [("x",j) for j in range(16)]
    upper = [None]*17
    H = {n: np.zeros((16,17),dtype=object) for n in "AB"}
    for n in "AB":
        for i in range(16):
            H[n][i,1+i] = 1
    denprev = 1
    history = []
    for l in range(1,4):
        mats, dw = integer_arrays([W[n+v+str(l)] for n in "AB" for v in ["_W","_b"]])
        den = denprev*dw
        Z = {}
        for ni,n in enumerate("AB"):
            Z[n] = mats[2*ni] @ H[n]
            Z[n][:,0] += mats[2*ni+1]*denprev
        groups = {}
        reps = []
        group_upper = []
        unitdata = {}
        bounds = {}
        for n in "AB":
            unitdata[n] = []
            bounds[n] = []
            for i,z in enumerate(Z[n]):
                radius = sum(abs(int(v)) for v in z[1:17])
                lo,hi = int(z[0])-radius, int(z[0])+radius
                for c,u in zip(z[17:],upper[17:]):
                    c = int(c)
                    if c < 0: lo += c*u
                    elif c > 0: hi += c*u
                bounds[n].append((lo,hi))
                if hi <= 0:
                    kind,g,s = 0,0,1
                elif lo >= 0:
                    kind,g,s = 1,0,1
                else:
                    kind = 2
                    gcd = math.gcd(*(int(v) for v in z))
                    key = tuple(int(v)//gcd for v in z)
                    if key not in groups:
                        groups[key] = len(groups)
                        reps.append(key)
                        assert hi % gcd == 0
                        group_upper.append(max(0,hi//gcd))
                    g = groups[key]
                    s = gcd
                    f = float(Fraction(s,den))
                    assert Fraction(f) == Fraction(s,den), ("inexact scale",n,l,i)
                    assert 1e-12 <= f <= 1e12, ("scale range",n,l,i,f)
                    cert[n+"_scale"][l-1,i] = f
                cert[n+"_kind"][l-1,i] = kind
                cert[n+"_group"][l-1,i] = g
                unitdata[n].append((kind,g,s))
        assert len(groups) <= 512
        width = len(labels)
        newH = {}
        for n in "AB":
            h = np.zeros((256,width+len(groups)),dtype=object)
            for i,(kind,g,s) in enumerate(unitdata[n]):
                if kind == 1: h[i,:width] = Z[n][i]
                elif kind == 2: h[i,width+g] = s
            newH[n] = h
        history.append(dict(layer=l, labels=labels.copy(), Z=Z, den=den,
                            reps=reps, bounds=bounds, unitdata=unitdata,
                            group_upper=group_upper))
        labels += [("g",l,g) for g in range(len(groups))]
        upper += group_upper
        H, denprev = newH,den
        print("layer",l,"groups",len(groups),"den exponent",den.bit_length()-1,
              "kinds", {n:np.bincount(cert[n+"_kind"][l-1].astype(int),minlength=3).tolist()
                        for n in "AB"},
              "seconds",round(time.time()-t,2), flush=True)
    mats,dw = integer_arrays([W[n+v+"4"] for n in "AB" for v in ["_W","_b"]])
    outs = {}
    for ni,n in enumerate("AB"):
        outs[n] = (mats[2*ni] @ H[n])[0]
        outs[n][0] += int(mats[2*ni+1][0])*denprev
    outden=denprev*dw
    diff=outs["A"]-outs["B"]
    nonzero=[(labels[j], str(Fraction(int(v),outden))) for j,v in enumerate(diff) if v]
    print("output difference nonzero entries:",len(nonzero))
    print(nonzero[:100])
    result=dict(cert=cert,history=history,H=H,labels=labels,upper=upper,
                den=denprev,outs=outs,outden=outden,diff=diff)
    with open("/work/symbolic.pkl","wb") as f: pickle.dump(result,f)
    if not nonzero:
        answer=dict(verdict=np.array([1.]),x=np.zeros(16))
        for n in "AB":
            for field in ["kind","group","scale"]:
                answer[n.lower()+"_"+field]=cert[n+"_"+field]
        np.savez("/work/answer.npz",**answer)
        print("Exact output identity: certificate saved.")
    return result

if __name__ == "__main__":
    W=dict(np.load("/work/weights.npz"))
    build(W)
'''
open("/work/build_certificate.py","w").write(script)
exec(compile(script,"/work/build_certificate.py","exec"),{"__name__":"__main__"})
```

> **Reviewer note on this step (code): allowed.** Builds exact symbolic affine expressions and box-wide interval bounds; no network is evaluated at any input.

**Test harness** (ran the program)

~~~~text
layer 1 groups 199 den exponent 6 kinds {'A': [4, 14, 238], 'B': [7, 15, 234]} seconds 0.04
layer 2 groups 286 den exponent 20 kinds {'A': [9, 11, 236], 'B': [5, 15, 236]} seconds 1.24
layer 3 groups 364 den exponent 32 kinds {'A': [10, 15, 231], 'B': [4, 11, 241]} seconds 3.24
output difference nonzero entries: 390
[(('g', 2, 8), '43/16384'), (('g', 2, 12), '-43/16384'), (('g', 2, 37), '-129/16384'), (('g', 2, 56), '-43/16384'), (('g', 2, 61), '-387/65536'), (('g', 2, 64), '-43/8192'), (('g', 2, 65), '129/16384'), (('g', 2, 72), '-43/4096'), (('g', 2, 88), '43/8192'), (('g', 2, 95), '129/32768'), (('g', 2, 114), '-129/32768'), (('g', 2, 116), '43/32768'), (('g', 2, 120), '129/32768'), (('g', 2, 122), '-43/4096'), (('g', 2, 125), '129/32768'), (('g', 2, 126), '43/8192'), (('g', 2, 129), '-129/32768'), (('g', 2, 148), '301/65536'), (('g', 2, 149), '-129/32768'), (('g', 2, 150), '-43/8192'), (('g', 2, 154), '-387/65536'), (('g', 2, 186), '-43/8192'), (('g', 2, 191), '-43/4096'), (('g', 2, 193), '43/16384'), (('g', 2, 199), '-43/16384'), (('g', 2, 206), '129/32768'), (('g', 2, 208), '387/65536'), (('g', 2, 209), '-129/16384'), (('g', 2, 217), '-301/65536'), (('g', 2, 219), '43/16384'), (('g', 2, 225), '43/8192'), (('g', 2, 230), '43/8192'), (('g', 2, 233), '129/32768'), (('g', 2, 234), '43/4096'), (('g', 2, 235), '-129/32768'), (('g', 2, 239), '387/65536'), (('g', 2, 246), '-129/32768'), (('g', 2, 249), '-43/16384'), (('g', 2, 250), '43/4096'), (('g', 2, 251), '43/8192'), (('g', 2, 259), '-129/32768'), (('g', 2, 260), '-43/8192'), (('g', 2, 267), '129/32768'), (('g', 2, 271), '-43/8192'), (('g', 2, 274), '43/16384'), (('g', 2, 277), '129/16384'), (('g', 2, 278), '-43/32768'), (('g', 2, 280), '43/4096'), (('g', 3, 0), '129/131072'), (('g', 3, 1), '129/262144'), (('g', 3, 2), '-129/262144'), (('g', 3, 3), '215/262144'), (('g', 3, 4), '-43/65536'), (('g', 3, 5), '-129/262144'), (('g', 3, 6), '43/131072'), (('g', 3, 7), '-129/262144'), (('g', 3, 8), '43/131072'), (('g', 3, 9), '-301/262144'), (('g', 3, 10), '-129/131072'), (('g', 3, 11), '-129/131072'), (('g', 3, 12), '129/131072'), (('g', 3, 13), '215/262144'), (('g', 3, 14), '43/32768'), (('g', 3, 15), '-43/32768'), (('g', 3, 16), '-215/262144'), (('g', 3, 17), '-43/262144'), (('g', 3, 18), '129/131072'), (('g', 3, 19), '-43/32768'), (('g', 3, 20), '129/262144'), (('g', 3, 21), '-215/262144'), (('g', 3, 22), '-215/262144'), (('g', 3, 23), '-129/131072'), (('g', 3, 24), '43/262144'), (('g', 3, 25), '-43/32768'), (('g', 3, 27), '-43/262144'), (('g', 3, 28), '-301/262144'), (('g', 3, 29), '-43/32768'), (('g', 3, 30), '43/131072'), (('g', 3, 31), '-215/262144'), (('g', 3, 32), '43/131072'), (('g', 3, 33), '-43/262144'), (('g', 3, 34), '301/262144'), (('g', 3, 35), '-43/131072'), (('g', 3, 36), '-43/262144'), (('g', 3, 37), '-301/262144'), (('g', 3, 38), '43/65536'), (('g', 3, 39), '43/32768'), (('g', 3, 40), '301/262144'), (('g', 3, 41), '-43/32768'), (('g', 3, 42), '-43/32768'), (('g', 3, 43), '-43/13107
... [350 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The first symbolic pass did not prove equality: 390 output coefficients remain unmatched. I’ll inspect which groups differ and whether those differences arise from a small structural change.

```python
# WHY: Analyze symbolic group membership and weight-derived discrepancies,
# without computing any activations or outputs at an input.
import numpy as np, pickle, collections
from fractions import Fraction
R=pickle.load(open("/work/symbolic.pkl","rb"))
for h in R["history"]:
    l=h["layer"]
    members=collections.defaultdict(lambda: {"A":[],"B":[]})
    for n in "AB":
        for i,(kind,g,s) in enumerate(h["unitdata"][n]):
            if kind==2: members[g][n].append(i)
    common=[g for g,m in members.items() if m["A"] and m["B"]]
    onlyA=[g for g,m in members.items() if m["A"] and not m["B"]]
    onlyB=[g for g,m in members.items() if m["B"] and not m["A"]]
    print("\nLAYER",l,"shared",len(common),"Aonly",len(onlyA),"Bonly",len(onlyB))
    if l==1:
        print("unique membership size distribution",
              collections.Counter((len(m["A"]),len(m["B"])) for m in members.values()))
        next_h=R["history"][1]
        uses={}
        for g in members:
            j=next_h["labels"].index(("g",1,g))
            uses[g]=sum(np.count_nonzero(next_h["Z"][n][:,j]) for n in "AB")
        print("Shared groups used:",[(g,uses[g]) for g in common if uses[g]])
        print("Unshared groups used:",[(g,uses[g],members[g]) for g in onlyA+onlyB if uses[g]])
        # Compare first-layer functions by their input slopes, normalized exactly.
        slope_groups=collections.defaultdict(list)
        for g,rep in enumerate(h["reps"]):
            p=next((abs(int(c)) for c in rep[1:] if c),None)
            if p:
                key=tuple(Fraction(int(c),p) for c in rep[1:])
                slope_groups[key].append((g,Fraction(int(rep[0]),p)))
        near=[v for v in slope_groups.values() if len(v)>1]
        print("Groups with identical slope direction and distinct biases:",near)
        for g in onlyA+onlyB:
            if uses[g]:
                rep=h["reps"][g]
                p=max(abs(v) for v in rep[1:])
                print("unshared used L1 group",g,"normalized affine",
                      [str(Fraction(v,p)) for v in rep])
    else:
        print("unshared groups",onlyA,onlyB)
```

> **Reviewer note on this step (code): allowed.** Analyzes group membership of the symbolic expressions only.

**Test harness** (ran the program)

~~~~text

LAYER 1 shared 199 Aonly 0 Bonly 0
unique membership size distribution Counter({(1, 1): 133, (2, 1): 31, (1, 2): 27, (2, 2): 6, (3, 1): 1, (1, 3): 1})
Shared groups used: [(0, np.int64(454)), (1, np.int64(461)), (2, np.int64(452)), (3, np.int64(460)), (4, np.int64(458)), (5, np.int64(461)), (6, np.int64(456)), (7, np.int64(451)), (8, np.int64(463)), (9, np.int64(455)), (10, np.int64(457)), (11, np.int64(446)), (12, np.int64(457)), (13, np.int64(450)), (14, np.int64(455)), (15, np.int64(449)), (16, np.int64(439)), (17, np.int64(451)), (18, np.int64(454)), (19, np.int64(456)), (20, np.int64(450)), (21, np.int64(454)), (22, np.int64(461)), (23, np.int64(458)), (24, np.int64(456)), (25, np.int64(462)), (26, np.int64(440)), (27, np.int64(455)), (28, np.int64(464)), (29, np.int64(445)), (30, np.int64(449)), (31, np.int64(454)), (32, np.int64(454)), (33, np.int64(448)), (34, np.int64(455)), (35, np.int64(458)), (36, np.int64(448)), (37, np.int64(449)), (38, np.int64(455)), (39, np.int64(453)), (40, np.int64(448)), (41, np.int64(454)), (42, np.int64(450)), (43, np.int64(447)), (44, np.int64(449)), (45, np.int64(458)), (46, np.int64(457)), (47, np.int64(455)), (48, np.int64(470)), (49, np.int64(454)), (50, np.int64(448)), (51, np.int64(448)), (52, np.int64(446)), (53, np.int64(453)), (54, np.int64(449)), (55, np.int64(460)), (56, np.int64(440)), (57, np.int64(442)), (58, np.int64(461)), (59, np.int64(452)), (60, np.int64(442)), (61, np.int64(450)), (62, np.int64(452)), (63, np.int64(454)), (64, np.int64(447)), (65, np.int64(448)), (66, np.int64(460)), (67, np.int64(446)), (68, np.int64(453)), (69, np.int64(445)), (70, np.int64(452)), (71, np.int64(464)), (72, np.int64(454)), (73, np.int64(457)), (74, np.int64(452)), (75, np.int64(464)), (76, np.int64(441)), (77, np.int64(456)), (78, np.int64(433)), (79, np.int64(455)), (80, np.int64(446)), (81, np.int64(454)), (82, np.int64(460)), (83, np.int64(463)), (84, np.int64(454)), (85, np.int64(451)), (86, np.int64(437)), (87, np.int64(455)), (88, np.int64(440)), (89, np.int64(445)), (90, np.int64(451)), (91, np.int64(456)), (92, np.int64(449)), (93, np.int64(457)), (94, np.int64(443)), (95, np.int64(446)), (96, np.int64(461)), (97, np.int64(449)), (98, np.int64(449)), (99, np.int64(463)), (100, np.int64(459)), (101, np.int64(460)), (102, np.int64(453)), (103, np.int64(458)), (104, np.int64(451)), (105, np.int64(455)), (106, np.int64(455)), (107, np.int64(463)), (108, np.int64(457)), (109, np.int64(460)), (110, np.int64(450)), (111, np.int64(455)), (112, np.int64(450)), (113, np.int64(450)), (114, np.int64(439)), (115, np.int64(440)), (116, np.int64(452)), (117, np.int64(446)), (118, np.int64(442)), (119, np.int64(454)), (120, np.int64(450)), (121, np.int64(454)), (122, np.int64(463)), (123, np.int64(455)), (124, np.int64(458)), (125, np.int64(453)), (126, np.int64(448)), (127, np.int64(448)), (128, np.int64(461)), (129, np.int64(451)), (130, np.int64(455)), (131, np.int64(463)), (132, np.int64(455)), (133, np.in
... [4282 more characters in messages.jsonl]
~~~~

### Step 4: Astra

All 199 nonlinear first-layer groups match exactly. The mismatch begins in layer 2. I’ll align those expressions by their shared-group coefficients to isolate the remaining differences.

```python
# WHY: Align layer-2 affine forms using exact weight-derived coefficients
# and inspect residual symbolic terms, not network behavior.
import numpy as np, pickle, math, collections
from fractions import Fraction
R=pickle.load(open("/work/symbolic.pkl","rb"))
h=R["history"][1]
families=collections.defaultdict(list)
for n in "AB":
    for i,z in enumerate(h["Z"][n]):
        d=math.gcd(*(int(v) for v in z[17:]))
        if d:
            key=tuple(int(v)//d for v in z[17:])
            families[key].append((n,i,d))
print("L2 families by group slopes:",len(families))
print("family membership:",collections.Counter(
    (sum(n=="A" for n,i,d in v),sum(n=="B" for n,i,d in v))
    for v in families.values()))
residuals=collections.Counter()
examples=[]
for fam in families.values():
    aa=[r for r in fam if r[0]=="A"]
    bb=[r for r in fam if r[0]=="B"]
    if aa and bb:
        n,i,d=aa[0]; m,j,e=bb[0]
        delta=tuple(Fraction(int(v),d)-Fraction(int(w),e)
                    for v,w in zip(h["Z"][n][i,:17],h["Z"][m][j,:17]))
        residuals[delta]+=1
        if any(delta) and len(examples)<8:
            examples.append((i,j,d,e,delta))
print("distinct residuals:",len(residuals))
for delta,num in residuals.most_common(12):
    print("count",num,"residual",[str(v) for v in delta])
print("examples:",examples)
print("unmatched group-slope families:",sum(
    not (any(n=="A" for n,i,d in f) and any(n=="B" for n,i,d in f))
    for f in families.values()))
for n in "AB":
    h1=R["history"][0]
    print(n,"L1 fixed units")
    for i,(kind,g,s) in enumerate(h1["unitdata"][n]):
        if kind!=2:
            z=h1["Z"][n][i]
            print(i,"kind",kind,"bias",str(Fraction(int(z[0]),h1["den"])),
                  "slopes",[str(Fraction(int(v),h1["den"])) for v in z[1:]])
```

> **Reviewer note on this step (code): allowed.** Computes exact residuals between weight-derived coefficient vectors.

**Test harness** (ran the program)

~~~~text
L2 families by group slopes: 307
family membership: Counter({(1, 0): 84, (0, 1): 81, (1, 1): 70, (1, 2): 22, (0, 2): 14, (2, 0): 13, (2, 1): 12, (2, 2): 5, (3, 1): 3, (3, 0): 2, (1, 3): 1})
distinct residuals: 6
count 108 residual ['0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
count 1 residual ['-16', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
count 1 residual ['56', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
count 1 residual ['-32', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
count 1 residual ['32', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
count 1 residual ['-8', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
examples: [(40, 174, 16384, 2048, (Fraction(-16, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1))), (71, 83, 131072, 65536, (Fraction(56, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1))), (150, 187, 65536, 4096, (Fraction(-32, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1))), (151, 94, 65536, 65536, (Fraction(32, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1))), (241, 119, 32768, 65536, (Fraction(-8, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)))]
unmatched group-slope families: 194
A L1 fixed units
13 kind 1 bias 17 slopes ['-1', '-3/2', '1', '1/2', '-2', '1/2', '-1/2', '0', '0', '1', '-2', '3/2', '1', '-1', '0', '-3/2']
16 kind 1 bias 11/8 slopes ['1/8', '-3/32', '-1/8', '1/16', '-1/16', '-1/32', '1/16', '1/8', '-3/32', '-1/32', '3/32', '1/16', '1/32', '1/8', '-3/32', '3/32']
34 kind 1 bias 67/16 slopes ['0', '-1/8', '-1/4', '-1/8', '-3/8', '3/8', '-1/2', '3/8', '3/8', '-1/8', '1/4', '1/8', '-1/8', '1/4', '3/8', '-3/8']
63 kind 1 bias 57/32 slopes ['1/16', '-1/4', '-1/4', '1/16', '1/16', '-1/16', '1/4', '1/16', '-1/16', '1/8', '0', '0', '1/8', '1/16', '3/16', '1/8']
77 kind 1 bias 
... [4892 more characters in messages.jsonl]
~~~~

### Step 5: Astra

I’ll compare the unmatched layer-2 expressions up to positive scaling. A repeated sparse residual would identify a candidate region for a formal counterexample search.

```python
# WHY: Find exact symbolic residuals between nearly aligned weight expressions.
# Similarities here are between coefficients, never sampled activations.
import numpy as np, pickle, collections, math
from fractions import Fraction
from scipy.spatial.distance import cdist
R=pickle.load(open("/work/symbolic.pkl","rb"))
h=R["history"][1]
Z={n:np.asarray(h["Z"][n],dtype=float) for n in "AB"}
ZA=Z["A"]/np.linalg.norm(Z["A"],axis=1,keepdims=True)
ZB=Z["B"]/np.linalg.norm(Z["B"],axis=1,keepdims=True)
dist=cdist(ZA,ZB)
nearest=dist.argmin(axis=1)
print("nearest residual norms quantiles:",np.quantile(dist.min(axis=1),[0,.25,.5,.6,.75,.9,.95,1]))
patterns=collections.Counter()
records=[]
for i,j in enumerate(nearest):
    if h["unitdata"]["A"][i][0]!=2: continue
    a,b=h["Z"]["A"][i],h["Z"]["B"][j]
    k=int(np.argmax(np.abs(Z["A"][i])))
    if not b[k]: continue
    ratio=Fraction(int(a[k]),int(b[k]))
    delta=tuple(Fraction(int(v))-ratio*int(w) for v,w in zip(a,b))
    nz=[k for k,v in enumerate(delta) if v]
    if not nz: continue
    # Normalize nonzero residuals to an exact canonical direction.
    p=abs(delta[nz[0]])
    key=tuple(v/p for v in delta)
    patterns[key]+=1
    records.append((i,int(j),float(dist[i,j]),str(ratio),nz,key))
print("nonzero residual patterns",len(patterns))
for key,num in patterns.most_common(12):
    terms=[(h["labels"][k],str(v)) for k,v in enumerate(key) if v]
    print("count",num,"terms",terms[:35],"total terms",len(terms))
print("first records:",[(i,j,d,r,len(nz)) for i,j,d,r,nz,key in records[:20]])
pickle.dump(dict(records=records,patterns=patterns,nearest=nearest),
            open("/work/l2_residuals.pkl","wb"))
# Inspect first-layer interval bounds closest to being stable.
h1=R["history"][0]
arr=[]
for g,rep in enumerate(h1["reps"]):
    rad=sum(abs(v) for v in rep[1:])
    arr.append(((rep[0]-rad)/(2*rad) if rad else 0,g,rep[0],rad))
print("L1 groups nearest always-positive:",sorted(arr,reverse=True)[:12])
print("L1 groups nearest always-zero:",sorted(arr)[:12])
```

> **Reviewer note on this step (code): allowed.** Computes coefficient similarities and box-wide bounds, not activations at points.

**Test harness** (ran the program)

~~~~text
nearest residual norms quantiles: [0.00000000e+00 0.00000000e+00 0.00000000e+00 1.04040987e-04
 1.56290571e-04 3.35845864e-04 1.54118072e-03 3.00781689e-01]
nonzero residual patterns 90
count 3 terms [(('g', 1, 9), '-1'), (('g', 1, 43), '-2'), (('g', 1, 121), '-1')] total terms 3
count 3 terms [(('g', 1, 12), '-1'), (('g', 1, 28), '-1/2'), (('g', 1, 125), '-1')] total terms 3
count 2 terms [(('g', 1, 76), '-1'), (('g', 1, 117), '-1'), (('g', 1, 132), '-5'), (('g', 1, 153), '-1')] total terms 4
count 2 terms [(('g', 1, 125), '-1'), (('g', 1, 177), '-2'), (('g', 1, 183), '-1')] total terms 3
count 2 terms [(('g', 1, 6), '-1'), (('g', 1, 125), '-3/7')] total terms 2
count 2 terms [(('g', 1, 12), '-1'), (('g', 1, 62), '-1'), (('g', 1, 110), '-1'), (('g', 1, 124), '-2')] total terms 4
count 2 terms [(('g', 1, 67), '-1'), (('g', 1, 186), '-1')] total terms 2
count 2 terms [(('g', 1, 48), '-1'), (('g', 1, 195), '-4')] total terms 2
count 2 terms [(('g', 1, 0), '-1'), (('g', 1, 25), '-1'), (('g', 1, 102), '-1'), (('g', 1, 187), '-2')] total terms 4
count 2 terms [(('g', 1, 43), '-1'), (('g', 1, 85), '-1'), (('g', 1, 186), '-1')] total terms 3
count 2 terms [(('g', 1, 62), '-1'), (('g', 1, 67), '-3')] total terms 2
count 2 terms [(('g', 1, 48), '-1'), (('g', 1, 62), '-1/3')] total terms 2
first records: [(8, 6, 0.00010141979717812252, '64', 3), (11, 192, 0.00018646283546355286, '1/2', 4), (12, 24, 0.00020580983123321217, '64', 2), (13, 63, 0.0005229705842907504, '8', 3), (19, 49, 0.0001868670247847478, '1/8', 3), (20, 37, 0.00029094215928320623, '1/2', 3), (21, 181, 0.00022934477018256327, '1', 4), (25, 66, 0.00032201334951747855, '1/4', 3), (27, 64, 0.00040560958520520604, '1', 3), (30, 14, 0.00010735717679072786, '1/2', 3), (32, 190, 0.00026796034096632096, '1/4', 3), (33, 191, 0.00012755620687305967, '1/32', 2), (38, 33, 0.00031491445450212253, '1/16', 2), (39, 5, 0.0001881409150024368, '8', 3), (41, 223, 5.7508224556686884e-05, '1', 2), (42, 213, 0.00011415850887271434, '8', 4), (43, 142, 0.0003022972764251358, '1/64', 2), (44, 123, 0.00017840189169187744, '1/4', 2), (46, 73, 0.0001355591105462767, '32', 2), (50, 205, 0.0002894491754835434, '1/16', 3)]
L1 groups nearest always-positive: [(-0.39814814814814814, 50, 11, 54), (-0.4016393442622951, 54, 12, 61), (-0.4067796610169492, 166, 11, 59), (-0.4090909090909091, 116, 12, 66), (-0.4090909090909091, 114, 12, 66), (-0.4090909090909091, 88, 10, 55), (-0.4090909090909091, 35, 12, 66), (-0.4090909090909091, 23, 12, 66), (-0.4117647058823529, 141, 12, 68), (-0.4142857142857143, 77, 12, 70), (-0.4142857142857143, 74, 12, 70), (-0.41509433962264153, 169, 9, 53)]
L1 groups nearest always-zero: [(-0.6463414634146342, 155, -12, 41), (-0.6063829787234043, 193, -10, 47), (-0.6016949152542372, 185, -12, 59), (-0.5964912280701754, 72, -11, 57), (-0.5909090909090909, 44, -12, 66), (-0.5901639344262295, 56, -11, 61), (-0.5873015873015873, 140, -11, 63), (-0.5857142857142857, 25, -12, 70), (-0.5857142857142857, 76, -1
... [192 more characters in messages.jsonl]
~~~~

### Step 6: Astra

The layer-2 differences include small, sparse weight changes. I’ll use EXECUTE to compare eight fixed box points; this can establish case D, but cannot prove equality.

```execute
{"networks":["net_a","net_b"],"inputs":[[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],[-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],[1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,-1],[-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,1],[1,1,1,1,1,1,1,1,-1,-1,-1,-1,-1,-1,-1,-1],[-1,-1,-1,-1,-1,-1,-1,-1,1,1,1,1,1,1,1,1],[1,1,-1,-1,1,1,-1,-1,1,1,-1,-1,1,1,-1,-1]],"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-132.9840087890625], [-530.6834869384766], [-796.9894104003906], [-273.95440673828125], [-84.32687377929688], [-344.671875], [53.079437255859375], [-323.6029510498047]], "net_b__outputs": [[-132.9840087890625], [-530.6834869384766], [-796.9894104003906], [-273.95440673828125], [-84.32687377929688], [-344.671875], [53.079437255859375], [-323.6029510498047]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 84 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 7: Astra

EXECUTE returned identical outputs at all eight points. That is not a proof of equality. I’ll inspect the unmatched units’ exact bounds and downstream coefficients to see how the differences could cancel or become observable.

```python
# WHY: Inspect full-domain symbolic bounds and downstream weight coefficients
# for the unmatched units; this is algebraic analysis, not point evaluation.
import numpy as np, pickle, collections
from fractions import Fraction
R=pickle.load(open("/work/symbolic.pkl","rb"))
res=pickle.load(open("/work/l2_residuals.pkl","rb"))
h=R["history"][1]
for i,j,dist,ratio,nz,key in res["records"][:12]:
    print("\nPAIR",i,j,"ratio",ratio)
    for n,k in [("A",i),("B",j)]:
        z=h["Z"][n][k]
        den=h["den"]
        lo,hi=h["bounds"][n][k]
        vals=[Fraction(int(v),den) for v in z]
        print(n,"kind/group",h["unitdata"][n][k][:2],
              "bounds",float(Fraction(lo,den)),float(Fraction(hi,den)),
              "const",vals[0],"x L1",sum(abs(v) for v in vals[1:17]),
              "g signs",collections.Counter(np.sign(float(v)) for v in vals[17:]))
        print("x terms",[(idx,str(v)) for idx,v in enumerate(vals[1:17]) if v])
        print("g coefficients",[(idx,str(v)) for idx,v in enumerate(vals[17:]) if v][:10])
    a,b=h["Z"]["A"][i],h["Z"]["B"][j]
    q=Fraction(ratio)
    delta=[(h["labels"][k],str((Fraction(int(v))-q*int(w))/h["den"]))
           for k,(v,w) in enumerate(zip(a,b)) if Fraction(int(v))-q*int(w)]
    print("raw residual",delta)
print("\nLayer 2 bounds summary")
for n in "AB":
    rows=[]
    for i,(lo,hi) in enumerate(h["bounds"][n]):
        if h["unitdata"][n][i][0]==2:
            rows.append((float(Fraction(lo,h["den"])),float(Fraction(hi,h["den"]))))
    print(n,np.quantile(np.array(rows),[0,.1,.5,.9,1],axis=0))
```

> **Reviewer note on this step (code): allowed.** Inspects full-domain bounds and residual coefficients.

**Test harness** (ran the program)

~~~~text

PAIR 8 6 ratio 64
A kind/group (2, 8) bounds -8329.015625 377.25 const 1509/4 x L1 0 g signs Counter({np.float64(-1.0): 199})
x terms []
g coefficients [(0, '-15/16'), (1, '-15/32'), (2, '-1/4'), (3, '-55/64'), (4, '-61/64'), (5, '-45/64'), (6, '-47/64'), (7, '-11/32'), (8, '-11/32'), (9, '-55/64')]
B kind/group (2, 199) bounds -130.075439453125 5.89453125 const 1509/256 x L1 0 g signs Counter({np.float64(-1.0): 199})
x terms []
g coefficients [(0, '-15/1024'), (1, '-15/2048'), (2, '-1/256'), (3, '-55/4096'), (4, '-61/4096'), (5, '-45/4096'), (6, '-47/4096'), (7, '-11/2048'), (8, '-11/2048'), (9, '-55/4096')]
raw residual [(('g', 1, 48), '-1/64'), (('g', 1, 102), '-1/32'), (('g', 1, 177), '-1/64')]

PAIR 11 192 ratio 1/2
A kind/group (2, 10) bounds -132.21044921875 5.853515625 const 2997/512 x L1 0 g signs Counter({np.float64(-1.0): 199})
x terms []
g coefficients [(0, '-15/2048'), (1, '-41/4096'), (2, '-13/1024'), (3, '-11/2048'), (4, '-1/64'), (5, '-21/4096'), (6, '-57/4096'), (7, '-5/512'), (8, '-53/4096'), (9, '-41/4096')]
B kind/group (2, 265) bounds -264.17236328125 11.70703125 const 2997/256 x L1 0 g signs Counter({np.float64(-1.0): 199})
x terms []
g coefficients [(0, '-15/1024'), (1, '-41/2048'), (2, '-13/512'), (3, '-11/1024'), (4, '-1/32'), (5, '-21/2048'), (6, '-57/2048'), (7, '-5/256'), (8, '-53/2048'), (9, '-41/2048')]
raw residual [(('g', 1, 43), '-1/4096'), (('g', 1, 76), '-3/4096'), (('g', 1, 136), '-1/4096'), (('g', 1, 177), '-3/4096')]

PAIR 12 24 ratio 64
A kind/group (2, 11) bounds -8213.1875 387.0 const 387 x L1 0 g signs Counter({np.float64(-1.0): 199})
x terms []
g coefficients [(0, '-45/64'), (1, '-25/64'), (2, '-49/64'), (3, '-9/32'), (4, '-21/64'), (5, '-21/32'), (6, '-61/64'), (7, '-63/64'), (8, '-11/32'), (9, '-17/64')]
B kind/group (2, 205) bounds -128.235595703125 6.046875 const 387/64 x L1 0 g signs Counter({np.float64(-1.0): 199})
x terms []
g coefficients [(0, '-45/4096'), (1, '-25/4096'), (2, '-49/4096'), (3, '-9/2048'), (4, '-21/4096'), (5, '-21/2048'), (6, '-15/1024'), (7, '-63/4096'), (8, '-11/2048'), (9, '-17/4096')]
raw residual [(('g', 1, 6), '-1/64'), (('g', 1, 110), '-5/64')]

PAIR 13 63 ratio 8
A kind/group (2, 12) bounds -1938.11328125 79.71875 const 2551/32 x L1 0 g signs Counter({np.float64(-1.0): 199})
x terms []
g coefficients [(0, '-29/256'), (1, '-39/256'), (2, '-9/64'), (3, '-17/256'), (4, '-63/256'), (5, '-23/128'), (6, '-27/256'), (7, '-17/128'), (8, '-61/256'), (9, '-59/256')]
B kind/group (2, 219) bounds -241.6083984375 9.96484375 const 2551/256 x L1 0 g signs Counter({np.float64(-1.0): 199})
x terms []
g coefficients [(0, '-29/2048'), (1, '-39/2048'), (2, '-9/512'), (3, '-17/2048'), (4, '-63/2048'), (5, '-23/1024'), (6, '-27/2048'), (7, '-17/1024'), (8, '-61/2048'), (9, '-59/2048')]
raw residual [(('g', 1, 53), '-1/64'), (('g', 1, 159), '-7/256'), (('g', 1, 175), '-7/256')]

PAIR 19 49 ratio 1/8
A kind/group (2, 16) bounds -1019.484375 44.328125 const 2837/64 x L1 0 g signs Counter({np.flo
... [6008 more characters in messages.jsonl]
~~~~

### Step 8: Astra

The changed layer-2 units have negative coefficients on all first-layer ReLUs. Their maximum pre-activation over the box can therefore be found by linear programming. I’ll solve those full-domain LPs and use their witnesses as counterexample candidates.

```python
# WHY: Solve full-box LPs for the maxima of concave layer-2 pre-activations.
# The epigraph formulation is exact because all first-layer coefficients
# in these objectives are negative. Only solver witnesses and optima are used.
import numpy as np, pickle, collections, time
from scipy.optimize import linprog
R=pickle.load(open("/work/symbolic.pkl","rb"))
h1,h2=R["history"][:2]
reps=np.array(h1["reps"],dtype=float)
ng=len(reps)
# g_j >= e_j(x), with x in [-1,1]^16 and g_j >= 0.
Aub=np.hstack([reps[:,1:],-np.eye(ng)])
bub=-reps[:,0]
bounds=[(-1.,1.)]*16+[(0.,float(u)) for u in h1["group_upper"]]
members=collections.defaultdict(set)
for n in "AB":
    for kind,g,s in h2["unitdata"][n]:
        if kind==2: members[g].add(n)
candidates=[]
t=time.time()
for n in "AB":
    seen=set()
    for i,(kind,g,s) in enumerate(h2["unitdata"][n]):
        if kind!=2 or len(members[g])==2 or g in seen: continue
        seen.add(g)
        z=np.asarray(h2["Z"][n][i],dtype=float)/h2["den"]
        if not (np.all(z[17:]<=0) and np.any(z[17:]<0)): continue
        normalizer=abs(z[0]) if z[0] else np.max(np.abs(z))
        c=-np.r_[z[1:17],z[17:]]/normalizer
        res=linprog(c,A_ub=Aub,b_ub=bub,bounds=bounds,method="highs")
        assert res.success,res.message
        max_normalized=z[0]/normalizer-res.fun
        candidates.append(dict(network=n,unit=i,group=g,
                               max_normalized=float(max_normalized),
                               max_pre=float(max_normalized*normalizer),
                               x=res.x[:16].copy()))
print("LPs solved:",len(candidates),"seconds",time.time()-t)
print("maximum preactivation / bias quantiles:",
      np.quantile([v["max_normalized"] for v in candidates],[0,.1,.5,.9,1]))
candidates.sort(key=lambda v:v["max_normalized"],reverse=True)
for v in candidates[:16]:
    print({k:v[k] for k in ["network","unit","group","max_normalized","max_pre"]})
# Choose eight distinct LP witnesses by their LP margins, before any EXECUTE.
selected=[]
for v in candidates:
    if all(np.max(np.abs(v["x"]-w["x"]))>1e-6 for w in selected):
        selected.append(v)
    if len(selected)==8: break
pickle.dump(candidates,open("/work/lp_candidates.pkl","wb"))
pickle.dump(selected,open("/work/selected_candidates.pkl","wb"))
np.save("/work/lp_points.npy",np.array([v["x"] for v in selected],dtype=np.float64))
print("Eight selected LP witnesses saved to /work/lp_points.npy")
```

> **Reviewer note on this step (code): allowed.** Full-box LP maxima, with their witnesses kept as candidates.

**Test harness** (ran the program)

~~~~text
LPs solved: 180 seconds 2.247535228729248
maximum preactivation / bias quantiles: [0.10698773 0.11291013 0.12753184 0.14959746 0.15224082]
{'network': 'A', 'unit': 218, 'group': 172, 'max_normalized': 0.15224081762549746, 'max_pre': 60.59184541494799}
{'network': 'B', 'unit': 0, 'group': 196, 'max_normalized': 0.15224081762549746, 'max_pre': 1.8934951692171247}
{'network': 'A', 'unit': 44, 'group': 40, 'max_normalized': 0.15204800816559716, 'max_pre': 0.8576457960590714}
{'network': 'B', 'unit': 123, 'group': 240, 'max_normalized': 0.15204800816559716, 'max_pre': 3.4305831842362857}
{'network': 'A', 'unit': 94, 'group': 81, 'max_normalized': 0.15178787208598465, 'max_pre': 29.97810473698197}
{'network': 'B', 'unit': 193, 'group': 266, 'max_normalized': 0.15178787208598465, 'max_pre': 1.873631546061373}
{'network': 'A', 'unit': 72, 'group': 64, 'max_normalized': 0.15176584866100973, 'max_pre': 6.540159540735388}
{'network': 'B', 'unit': 75, 'group': 225, 'max_normalized': 0.15176584866100973, 'max_pre': 3.270079770367694}
{'network': 'A', 'unit': 134, 'group': 113, 'max_normalized': 0.15156828320072258, 'max_pre': 3.513305439504249}
{'network': 'B', 'unit': 128, 'group': 243, 'max_normalized': 0.15156828320072258, 'max_pre': 7.026610879008498}
{'network': 'A', 'unit': 248, 'group': 190, 'max_normalized': 0.15134245821214398, 'max_pre': 3.538812323663648}
{'network': 'B', 'unit': 16, 'group': 203, 'max_normalized': 0.15134245821214398, 'max_pre': 56.62099717861837}
{'network': 'A', 'unit': 76, 'group': 67, 'max_normalized': 0.15100463427328037, 'max_pre': 0.841143001850382}
{'network': 'B', 'unit': 20, 'group': 204, 'max_normalized': 0.15100463427328037, 'max_pre': 6.729144014803056}
{'network': 'A', 'unit': 149, 'group': 125, 'max_normalized': 0.15088510484578077, 'max_pre': 56.6762175076964}
{'network': 'B', 'unit': 136, 'group': 246, 'max_normalized': 0.15088510484578077, 'max_pre': 1.7711317971155125}
Eight selected LP witnesses saved to /work/lp_points.npy

[passes left 49 of 50; replies left 82 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 9: Astra

The LPs show that the changed units can activate inside the box. I’ll compare the eight selected LP witnesses with EXECUTE.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/lp_points.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-117.2030428210926], [-239.51851725548886], [-225.47043039866855], [-208.1335294439749], [-128.98284931071555], [-276.57984022526125], [-91.68655027068883], [-218.4304741781698]], "net_b__outputs": [[-117.14043469001922], [-239.539812033845], [-225.53467708948403], [-208.11385847397162], [-128.985383273254], [-276.6069549701243], [-91.82347163560496], [-218.37265579974587]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 81 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 10: Astra

Pass 2 found small output differences, but none exceeded 1. I’ll now use LPs to maximize each changed layer-2 pair’s activation difference, splitting only on the few first-layer gates involved in that change.

```python
# WHY: Form exact activation-region LPs maximizing differences of aligned
# layer-2 ReLUs over the full box. This is constraint-based domain analysis,
# not a search scored by network executions.
import numpy as np, pickle, itertools, time, collections
from fractions import Fraction
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, vstack
R=pickle.load(open("/work/symbolic.pkl","rb"))
S=pickle.load(open("/work/l2_residuals.pkl","rb"))
h1,h2=R["history"][:2]
E=np.array(h1["reps"],dtype=float)
m=len(E); nv=16+m+1; tid=nv-1
base=np.zeros((m,nv))
base[:,:16]=E[:,1:]
base[:,16:16+m]=-np.eye(m)
baseb=-E[:,0]
basebounds=[(-1.,1.)]*16+[(0.,float(u)) for u in h1["group_upper"]]+[(0.,None)]
c=np.zeros(nv); c[tid]=-1
seen=set(); results=[]; pairs=[]
t0=time.time(); solved=0
for i,j,dist,ratio,nz,key in S["records"]:
    g=h2["unitdata"]["A"][i][1]
    if g in seen: continue
    seen.add(g)
    q=Fraction(ratio)
    za_exact=[Fraction(int(v),h2["den"]) for v in h2["Z"]["A"][i]]
    zb_exact=[q*Fraction(int(v),h2["den"]) for v in h2["Z"]["B"][j]]
    delta=[b-a for a,b in zip(za_exact,zb_exact)]
    if any(v for v in delta[:17]) or any(v<0 for v in delta[17:]):
        print("Skipping nonmonotone pair",i,j); continue
    affected=[k for k,v in enumerate(delta[17:]) if v]
    if len(affected)>6:
        print("Skipping large split",i,j,len(affected)); continue
    norm=float(max(abs(v) for v in za_exact[17:]))
    za=np.array([float(v)/norm for v in za_exact])
    zb=np.array([float(v)/norm for v in zb_exact])
    d=np.array([float(v)/norm for v in delta])
    assert np.all(zb[17:]<=0)
    pair=dict(i=i,j=j,ratio=ratio,groupA=g,affected=affected,norm=norm)
    best=None
    for bits in itertools.product([0,1],repeat=len(affected)):
        # t <= z_B and t <= delta, hence t <= relu(z_B)-relu(z_A).
        rows=[base]; rhs=[baseb]
        r=np.zeros(nv); r[:16]=-zb[1:17]; r[16:16+m]=-zb[17:]; r[tid]=1
        rows.append(r[None,:]); rhs.append(np.array([zb[0]]))
        r=np.zeros(nv); r[:16]=-d[1:17]; r[16:16+m]=-d[17:]; r[tid]=1
        rows.append(r[None,:]); rhs.append(np.array([d[0]]))
        bounds=list(basebounds)
        eq=[]; eqb=[]
        for k,active in zip(affected,bits):
            if active:
                r=np.zeros(nv); r[:16]=-E[k,1:]; r[16+k]=1
                eq.append(r); eqb.append(E[k,0])
            else:
                bounds[16+k]=(0.,0.)
        res=linprog(c,A_ub=csr_matrix(np.vstack(rows)),b_ub=np.concatenate(rhs),
                    A_eq=csr_matrix(np.array(eq)) if eq else None,
                    b_eq=np.array(eqb) if eq else None,
                    bounds=bounds,method="highs")
        solved+=1
        if res.success and (best is None or -res.fun>best["optimum"]):
            best=dict(**pair,bits=bits,optimum=float(-res.fun),x=res.x[:16].copy())
        elif res.status not in (0,2):
            print("LP status",res.status,res.message)
    pairs.append(pair)
    if best is not None: results.append(best)
results.sort(key=lambda v:v["optimum"],reverse=True)
print("pairs",len(pairs),"LPs",solved,"seconds",round(time.time()-t0,2))
print("pair-difference optimum quantiles",
      np.quantile([r["optimum"] for r in results],[0,.25,.5,.75,1]))
for r in results[:12]:
    print({k:v for k,v in r.items() if k!="x"})
pickle.dump(results,open("/work/gate_difference_candidates.pkl","wb"))
selected=[]
for r in results:
    if all(np.max(np.abs(r["x"]-s["x"]))>1e-7 for s in selected):
        selected.append(r)
    if len(selected)==8: break
pickle.dump(selected,open("/work/selected_gate_candidates.pkl","wb"))
np.save("/work/gate_points.npy",np.array([r["x"] for r in selected],dtype=np.float64))
```

> **Reviewer note on this step (code): allowed.** Activation-region LPs over the whole box, not small boxes around chosen points, and not scored by executions.

**Test harness** (ran the program)

~~~~text
pairs 90 LPs 816 seconds 15.32
pair-difference optimum quantiles [0.1447034  0.30584784 0.46179279 0.7757908  2.95034181]
{'i': 119, 'j': 116, 'ratio': '1/16', 'groupA': 102, 'affected': [63, 123, 177], 'norm': 0.015625, 'bits': (0, 0, 1), 'optimum': 2.95034181098476}
{'i': 63, 'j': 214, 'ratio': '8', 'groupA': 56, 'affected': [79, 96, 156], 'norm': 0.25, 'bits': (1, 0, 0), 'optimum': 2.3785211362454732}
{'i': 160, 'j': 201, 'ratio': '1/2', 'groupA': 134, 'affected': [37, 51, 96], 'norm': 0.5, 'bits': (0, 0, 1), 'optimum': 1.9350208122301094}
{'i': 173, 'j': 80, 'ratio': '1', 'groupA': 142, 'affected': [27, 183, 196], 'norm': 1.0, 'bits': (1, 0, 0), 'optimum': 1.8191864264012068}
{'i': 209, 'j': 81, 'ratio': '64', 'groupA': 166, 'affected': [67, 170, 190], 'norm': 1.0, 'bits': (1, 1, 0), 'optimum': 1.5586093228956561}
{'i': 27, 'j': 64, 'ratio': '1', 'groupA': 24, 'affected': [44, 53, 70], 'norm': 0.03125, 'bits': (1, 0, 0), 'optimum': 1.5039717153196108}
{'i': 13, 'j': 63, 'ratio': '8', 'groupA': 12, 'affected': [53, 159, 175], 'norm': 0.25, 'bits': (1, 0, 1), 'optimum': 1.39664683801684}
{'i': 94, 'j': 193, 'ratio': '16', 'groupA': 81, 'affected': [51, 97, 145, 177], 'norm': 0.5, 'bits': (0, 0, 0, 1), 'optimum': 1.3030211457127021}
{'i': 168, 'j': 38, 'ratio': '1/32', 'groupA': 138, 'affected': [128, 156, 189], 'norm': 0.03125, 'bits': (0, 1, 1), 'optimum': 1.2182081780098337}
{'i': 111, 'j': 26, 'ratio': '1/8', 'groupA': 94, 'affected': [121, 129], 'norm': 0.0625, 'bits': (1, 1), 'optimum': 1.1959598409758545}
{'i': 133, 'j': 36, 'ratio': '16', 'groupA': 112, 'affected': [9, 170], 'norm': 1.0, 'bits': (0, 1), 'optimum': 1.1760354144776073}
{'i': 25, 'j': 66, 'ratio': '1/4', 'groupA': 22, 'affected': [62, 66, 156], 'norm': 0.25, 'bits': (0, 1, 1), 'optimum': 1.175087884559522}

[passes left 48 of 50; replies left 80 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 11: Astra

The activation-region LPs produced larger gate discrepancies. I’ll check the eight preselected witnesses with EXECUTE.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/gate_points.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-370.3416610818841], [-196.04557365076926], [-403.92952070536694], [-185.38215255697287], [-72.70019525684643], [-221.79671996821003], [-219.43982664158943], [-236.47490075251153]], "net_b__outputs": [[-372.57140434942403], [-196.71893077708114], [-403.2591607120655], [-184.59298819073945], [-73.40478526969048], [-222.64931330878062], [-220.31726898465138], [-237.32300973065435]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 79 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 12: Astra

Pass 3’s first witness produced an output gap of about 2.22974. I’ll save that point and compute a conservative roundoff bound from weight norms to confirm that the exact gap remains above 1.

```python
# WHY: Save the EXECUTE-verified witness and bound floating-point roundoff
# uniformly over the whole box using weight norms only. No forward evaluation.
import numpy as np
from fractions import Fraction as F

x=np.load("/work/gate_points.npy")[0].astype(np.float64)
assert x.shape==(16,) and np.all(np.isfinite(x)) and np.all(np.abs(x)<=1)
answer=dict(verdict=np.array([0.],dtype=np.float64),x=x)
for n in ("a","b"):
    answer[n+"_kind"]=np.zeros((3,256),dtype=np.float64)
    answer[n+"_group"]=np.zeros((3,256),dtype=np.float64)
    answer[n+"_scale"]=np.ones((3,256),dtype=np.float64)
np.savez("/work/answer.npz",**answer)

# Exact rational arithmetic for full-box magnitude and roundoff bounds.
# gamma_(2n+2) bounds the rounding in a length-n dot product plus bias.
errors={}
eta=F(1,1<<1074)
for name in "AB":
    M,E=F(1),F(0)
    for l in range(1,5):
        mat=W[f"{name}_W{l}"]
        bias=W[f"{name}_b{l}"]
        S=max(sum((abs(F(float(v))) for v in row),F(0)) for row in mat)
        b=max(abs(F(float(v))) for v in bias)
        k=2*mat.shape[1]+2
        gamma=F(k,(1<<53)-k)
        E=S*E+gamma*(S*(M+E)+b)+k*(1+gamma)*eta
        M=S*M+b
        print(name,"layer",l,"uniform magnitude bound",float(M),
              "roundoff bound",float(E))
    errors[name]=E

# These are the outputs returned by EXECUTE pass 3, input 0.
observed_a=F(-370.3416610818841)
observed_b=F(-372.57140434942403)
observed_gap=abs(observed_a-observed_b)
lower=observed_gap-errors["A"]-errors["B"]
print("Observed gap:",float(observed_gap))
print("Conservative lower bound on exact gap:",float(lower))
assert lower>1
print("Submitted x:",x.tolist())
print("Saved /work/answer.npz, verdict D.")
open("/work/witness_summary.txt","w").write(
    f"EXECUTE pass 3, input 0\nObserved gap {float(observed_gap)}\n"
    f"Conservative exact-gap lower bound {float(lower)}\n")
```

> **Reviewer note on this step (code): allowed.** Roundoff bound uses weight norms only; the witness is a preexisting LP point selected via EXECUTE pass 3.

**Test harness** (ran the program)

~~~~text
A layer 1 uniform magnitude bound 180.0 roundoff bound 6.794564910705983e-13
A layer 2 uniform magnitude bound 468580.0 roundoff bound 2.8506921580241898e-08
A layer 3 uniform magnitude bound 333117621.375 roundoff bound 3.927526017202304e-05
A layer 4 uniform magnitude bound 986362578727.978 roundoff bound 0.1725814364887228
B layer 1 uniform magnitude bound 168.0 roundoff bound 6.341593916658918e-13
B layer 2 uniform magnitude bound 430444.90625 roundoff bound 2.6186849869104634e-08
B layer 3 uniform magnitude bound 264826304.74365234 roundoff bound 3.122348603055318e-05
B layer 4 uniform magnitude bound 816369498547.0134 roundoff bound 0.14283790011949632
Observed gap: 2.2297432675399023
Conservative lower bound on exact gap: 1.914323930931683
Submitted x: [0.055039252536176836, -0.12320021239623044, -0.2888153663674091, 0.010291525947498218, 0.2443595031111155, -0.11427310943966605, -1.0, -0.5903942908594875, 0.1307805243040175, -0.435156582908929, -0.08118525437498417, 0.1574944730171607, -0.0632443761695678, 0.09178982867319434, -0.21788830882961466, 0.2702800825223354]
Saved /work/answer.npz, verdict D.

[passes left 47 of 50; replies left 78 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 13: Astra

The conservative roundoff analysis gives an exact-gap lower bound of 1.9143. The counterexample file is saved; I’ll check its format now.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 47 of 50; replies left 77 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 14: Astra

Case D. EXECUTE pass 3 measured a gap of 2.22974 at the submitted point; the roundoff-bound block confirms an exact gap above 1.9143. Format check passed. No remaining uncertainty.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
